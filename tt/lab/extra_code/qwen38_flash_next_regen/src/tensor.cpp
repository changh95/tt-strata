// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "tensor.h"

#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace {

size_t checked_product(const std::vector<uint64_t> &shape, size_t first) {
    size_t result = 1;
    for (size_t i = first; i < shape.size(); ++i) {
        if (shape[i] > SIZE_MAX || result > SIZE_MAX / size_t(shape[i])) {
            throw std::runtime_error("tensor is too large");
        }
        result *= size_t(shape[i]);
    }
    return result;
}

uint16_t load_u16(const std::byte *data) {
    uint16_t result;
    std::memcpy(&result, data, sizeof(result));
    return result;
}

constexpr float make_mxfp4_scale(uint8_t exponent) {
    uint32_t bits;
    if (exponent < 2) {
        bits = 0x00200000u << exponent;
    } else {
        bits = uint32_t(exponent - 1) << 23;
    }
    return std::bit_cast<float>(bits);
}

struct Mxfp4ScaleTable {
    float values[256];
};

constexpr Mxfp4ScaleTable make_mxfp4_scale_table() {
    Mxfp4ScaleTable table{};
    for (size_t scale = 0; scale < 256; ++scale) {
        table.values[scale] = make_mxfp4_scale(uint8_t(scale));
    }
    return table;
}

constexpr Mxfp4ScaleTable mxfp4_scale_table = make_mxfp4_scale_table();
using f32x16 = float __attribute__((vector_size(64)));
using i32x16 = int32_t __attribute__((vector_size(64)));
using i8x16 = int8_t __attribute__((vector_size(16)));

[[gnu::always_inline]]
inline float reduce_f32x16(const f32x16 *value) {
    float sum = 0.0f;
    for (size_t i = 0; i < 16; ++i) {
        sum += (*value)[i];
    }
    return sum;
}

[[gnu::always_inline]]
inline void q8_0_vector_fma_block(const std::byte *source, const float *input, f32x16 &acc0, f32x16 &acc1) {
    i8x16 q0_i8;
    i8x16 q1_i8;
    f32x16 x0;
    f32x16 x1;

    std::memcpy(&q0_i8, source + 2, sizeof(q0_i8));
    std::memcpy(&q1_i8, source + 18, sizeof(q1_i8));
    std::memcpy(&x0, input, sizeof(x0));
    std::memcpy(&x1, input + 16, sizeof(x1));

    const i32x16 q0_i32 = __builtin_convertvector(q0_i8, i32x16);
    const i32x16 q1_i32 = __builtin_convertvector(q1_i8, i32x16);
    const float scale = fp16_to_fp32(load_u16(source));
    const f32x16 q0 = __builtin_convertvector(q0_i32, f32x16) * scale;
    const f32x16 q1 = __builtin_convertvector(q1_i32, f32x16) * scale;

    acc0 += q0 * x0;
    acc1 += q1 * x1;
}

} // namespace

size_t tensor_row_bytes(const GgufTensor &tensor) {
    if (tensor.shape.empty() || tensor.shape[0] > SIZE_MAX) {
        throw std::runtime_error("invalid tensor shape");
    }
    const size_t n = size_t(tensor.shape[0]);
    switch (tensor.type) {
        case tensor_f32:
            return n * 4;
        case tensor_q8_0:
            if (n % 32) {
                throw std::runtime_error("Q8_0 row is not a multiple of 32");
            }
            return n / 32 * 34; // fp16 scale + 32 signed bytes
        case tensor_mxfp4:
            if (n % 32) {
                throw std::runtime_error("MXFP4 row is not a multiple of 32");
            }
            return n / 32 * 17; // E8M0 scale + 32 packed E2M1 values
        default:
            break;
    }
    // Other ggml types only need their sizes here (the DeepSeek pack's shards are opened to read rows, not to compute):
    // type -> elements and bytes per block, from ggml-common.h (as tt/tools/gguf_header.py).
    struct Block {
        uint32_t type, elements, bytes;
    };
    static constexpr Block blocks[] = {
        {1, 1, 2},      // F16
        {10, 256, 84},  // Q2_K
        {11, 256, 110}, // Q3_K
        {12, 256, 144}, // Q4_K
        {13, 256, 176}, // Q5_K
        {14, 256, 210}, // Q6_K
        {16, 256, 66},  // IQ2_XXS
        {17, 256, 74},  // IQ2_XS
        {18, 256, 98},  // IQ3_XXS
        {19, 256, 50},  // IQ1_S
        {20, 32, 18},   // IQ4_NL
        {21, 256, 110}, // IQ3_S
        {22, 256, 82},  // IQ2_S
        {23, 256, 136}, // IQ4_XS
        {24, 1, 1},     // I8
        {25, 1, 2},     // I16
        {26, 1, 4},     // I32
        {27, 1, 8},     // I64
        {28, 1, 8},     // F64
        {29, 256, 56},  // IQ1_M
        {30, 1, 2},     // BF16
    };
    for (const Block &block : blocks) {
        if (block.type == tensor.type) {
            if (n % block.elements) {
                throw std::runtime_error("tensor type " + std::to_string(tensor.type) + ": row of " + std::to_string(n) +
                                         " is not a multiple of " + std::to_string(block.elements));
            }
            return n / block.elements * block.bytes;
        }
    }
    throw std::runtime_error("unsupported tensor type " + std::to_string(tensor.type));
}

size_t tensor_bytes(const GgufTensor &tensor) {
    return tensor_row_bytes(tensor) * checked_product(tensor.shape, 1);
}

float fp16_to_fp32(uint16_t half) {
    return float(std::bit_cast<_Float16>(half));
}

float mxfp4_scale(uint8_t exponent) {
    return mxfp4_scale_table.values[exponent];
}

[[gnu::target_clones("arch=x86-64-v4", "default")]]
void load_token_embedding_q8_0(const GgufTensor &tensor, size_t row, float *output) {
    const size_t n = size_t(tensor.shape[0]);
    const size_t row_bytes = n / 32 * 34;
    const std::byte *data = tensor.data + row * row_bytes;
    for (size_t block = 0; block < n / 32; ++block) {
        const std::byte *source = data + block * 34;
        const float scale = fp16_to_fp32(load_u16(source));
        const auto *quants = (const int8_t *)(source + 2);
        for (size_t i = 0; i < 32; ++i) {
            output[block * 32 + i] = scale * quants[i];
        }
    }
}

[[gnu::target_clones("arch=x86-64-v4", "default")]]
void matvec_add_f32(const GgufTensor &matrix, const GgufTensor &bias, const float *input, float *output) {
    const size_t columns = size_t(matrix.shape[0]);
    const size_t rows = size_t(matrix.shape[1]);

    const float *weights = (const float *)matrix.data;
    const float *bias_values = (const float *)bias.data;
    for (size_t row = 0; row < rows; ++row) {
        float sum = bias_values[row];
        for (size_t column = 0; column < columns; ++column) {
            sum += weights[row * columns + column] * input[column];
        }
        output[row] = sum;
    }
}

[[gnu::target_clones("arch=x86-64-v4", "default")]]
void matvec_q8_0(const GgufTensor &matrix, const float *input, float *output) {
    const size_t columns = size_t(matrix.shape[0]);
    const size_t rows = size_t(matrix.shape[1]);
    const size_t row_bytes = columns / 32 * 34;

    for (size_t row = 0; row < rows; ++row) {
        const std::byte *data = matrix.data + row * row_bytes;
        f32x16 acc0 = {};
        f32x16 acc1 = {};
        for (size_t block = 0; block < columns / 32; ++block) {
            q8_0_vector_fma_block(data + block * 34, input + block * 32, acc0, acc1);
        }
        const f32x16 acc = acc0 + acc1;
        output[row] = reduce_f32x16(&acc);
    }
}

[[gnu::target_clones("arch=x86-64-v4", "default")]]
void matvec_add_q8_0(const GgufTensor &matrix, const GgufTensor &bias, const float *input, float *output) {
    const size_t columns = size_t(matrix.shape[0]);
    const size_t rows = size_t(matrix.shape[1]);
    const size_t row_bytes = columns / 32 * 34;
    const float *bias_values = (const float *)bias.data;

    for (size_t row = 0; row < rows; ++row) {
        const std::byte *data = matrix.data + row * row_bytes;
        f32x16 acc0 = {};
        f32x16 acc1 = {};
        for (size_t block = 0; block < columns / 32; ++block) {
            q8_0_vector_fma_block(data + block * 34, input + block * 32, acc0, acc1);
        }
        const f32x16 acc = acc0 + acc1;
        output[row] = bias_values[row] + reduce_f32x16(&acc);
    }
}

[[gnu::target_clones("arch=x86-64-v4", "default")]]
void matmul_add_f32(const GgufTensor &matrix, const GgufTensor &bias, const float *input, size_t token_count,
                    float *output, float *workspace, float *transposed_input) {
    const size_t columns = size_t(matrix.shape[0]);
    const size_t rows = size_t(matrix.shape[1]);
    const float *bias_values = (const float *)bias.data;

    for (size_t token = 0; token < token_count; ++token) {
        for (size_t column = 0; column < columns; ++column) {
            transposed_input[column * token_count + token] = input[token * columns + column];
        }
    }

    const float *weights = (const float *)matrix.data;
    for (size_t row = 0; row < rows; ++row) {
        const float bias_value = bias_values[row];
        for (size_t token = 0; token < token_count; ++token) {
            workspace[token] = bias_value;
        }
        for (size_t column = 0; column < columns; ++column) {
            const float weight = weights[row * columns + column];
            const float *column_input = transposed_input + column * token_count;
            for (size_t token = 0; token < token_count; ++token) {
                workspace[token] += weight * column_input[token];
            }
        }
        for (size_t token = 0; token < token_count; ++token) {
            output[token * rows + row] = workspace[token];
        }
    }
}

[[gnu::target_clones("arch=x86-64-v4", "default")]]
void matmul_add_q8_0(const GgufTensor &matrix, const GgufTensor &bias, const float *input, size_t token_count,
                     float *output, float *workspace, float *transposed_input) {
    const size_t columns = size_t(matrix.shape[0]);
    const size_t rows = size_t(matrix.shape[1]);
    const size_t row_bytes = columns / 32 * 34;
    const float *bias_values = (const float *)bias.data;

    for (size_t token = 0; token < token_count; ++token) {
        for (size_t column = 0; column < columns; ++column) {
            transposed_input[column * token_count + token] = input[token * columns + column];
        }
    }

    const std::byte *expert_data = matrix.data;
    for (size_t row = 0; row < rows; ++row) {
        const std::byte *data = expert_data + row * row_bytes;
        const float bias_value = bias_values[row];
        for (size_t token = 0; token < token_count; ++token) {
            workspace[token] = bias_value;
        }
        for (size_t block = 0; block < columns / 32; ++block) {
            const std::byte *source = data + block * 34;
            const float scale = fp16_to_fp32(load_u16(source));
            const auto *quants = (const int8_t *)(source + 2);
            for (size_t i = 0; i < 32; ++i) {
                const float weight = scale * float(quants[i]);
                const float *column_input = transposed_input + (block * 32 + i) * token_count;
                for (size_t token = 0; token < token_count; ++token) {
                    workspace[token] += weight * column_input[token];
                }
            }
        }
        for (size_t token = 0; token < token_count; ++token) {
            output[token * rows + row] = workspace[token];
        }
    }
}

[[gnu::target_clones("arch=x86-64-v4", "default")]]
void rms_norm(const float *input, const GgufTensor &weights, float epsilon, float *output) {
    const size_t n = size_t(weights.shape[0]);
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        sum += input[i] * input[i];
    }
    const float scale = 1.0f / std::sqrt(sum / float(n) + epsilon);
    const float *weight = (const float *)weights.data;
    for (size_t i = 0; i < n; ++i) {
        output[i] = input[i] * scale * weight[i];
    }
}
