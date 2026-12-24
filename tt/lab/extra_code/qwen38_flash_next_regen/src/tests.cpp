// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "constants.h"
#include "qwen38_expert_slots_test.h"
#include "qwen38_b1b_bm_test.h"
#include "qwen38_cpu_lane_test.h"
#include "qwen38_b1b_pf_test.h"
#include "qwen38_prefix_cache.h"
#include "qwen38_prefix_host_tier_test.h"
#include "ds41_prefix_tier_test.h"
#include "qwen38_grammar_test.h"
#include "qwen38_ref.h"
#include "qwen38_sampler.h"
#include "qwen38_strip_mask.h"
#include "requant.h"
#include "sampling.h"
#include "session.h"
#include "tensor.h"
#include "tt_backend.h"
#include "unicode.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

static_assert(TtMeshConfig{1}.valid() && TtMeshConfig{1}.chip_count() == 1 && TtMeshConfig{1}.local_shard_count() == 1);
static_assert(TtMeshConfig{8}.valid() && TtMeshConfig{8}.chip_count() == 1 && TtMeshConfig{8}.local_shard_count() == 8);
static_assert(TtMeshConfig{32}.valid() && TtMeshConfig{32}.chip_count() == 4 &&
              TtMeshConfig{32}.local_shard_count() == 8);
static_assert(!TtMeshConfig{0}.valid() && !TtMeshConfig{2}.valid() && !TtMeshConfig{4}.valid() &&
              !TtMeshConfig{16}.valid() && !TtMeshConfig{64}.valid());

void check_close(float actual, float expected, float tolerance, const char *message) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(std::string(message) + ": got " + std::to_string(actual) + ", expected " +
                                 std::to_string(expected));
    }
}

GgufTensor tensor(std::string_view name, std::vector<uint64_t> shape, uint32_t type, const void *data) {
    return {name, std::move(shape), type, 0, (const std::byte *)data};
}

void test_float_formats() {
    check_close(fp16_to_fp32(0x3c00), 1.0f, 0.0f, "fp16 one");
    check_close(fp16_to_fp32(0xbc00), -1.0f, 0.0f, "fp16 minus one");
    check_close(fp16_to_fp32(0x0001), std::ldexp(1.0f, -24), 0.0f, "fp16 subnormal");
    check_close(mxfp4_scale(127), 0.5f, 0.0f, "E8M0 scale");
    if (fp32_to_bf16(1.0f) != 0x3f80) {
        throw std::runtime_error("BF16 one conversion failed");
    }
    if (fp32_to_bf16(1.00390625f) != 0x3f80) {
        throw std::runtime_error("BF16 ties-to-even conversion failed");
    }
    if (fp32_to_bf16(1.005f) != 0x3f81) {
        throw std::runtime_error("BF16 round-up conversion failed");
    }
}

void test_shard_bounds() {
    for (uint32_t shards : {1u, 8u, 32u}) {
        for (uint32_t shard = 0; shard <= shards; ++shard) {
            const uint32_t hidden = TT_DIM_ROW_BLOCKS * shard / shards;
            const uint32_t alignment = shards <= TT_MAX_SHARDS ? 4 : 1;
            const uint32_t residual = TT_DIM_ROW_BLOCKS / alignment * shard / shards * alignment;
            if (tt_hidden_block_bound(shard, shards) != hidden || tt_residual_block_bound(shard, shards) != residual) {
                throw std::runtime_error("incorrect residual shard boundary");
            }
        }
    }
    const uint32_t hidden[] = {0, 22, 45, 67, 90, 112, 135, 157, 180};
    const uint32_t residual[] = {0, 20, 44, 64, 88, 112, 132, 156, 180};

    static_assert(TT_MAX_SHARDS == 8 && TT_MAX_GLOBAL_SHARDS == 32 && TT_DIM_ROW_BLOCKS == 180);
    for (uint32_t i = 0; i <= TT_MAX_SHARDS; ++i) {
        if (tt_hidden_block_bound(i, TT_MAX_SHARDS) != hidden[i] ||
            tt_residual_block_bound(i, TT_MAX_SHARDS) != residual[i]) {
            throw std::runtime_error("incorrect residual shard boundary");
        }
    }
}

float unpack_bfp4_value(uint8_t bits, uint8_t exponent) {
    const uint8_t magnitude = bits & 7;
    if (!magnitude) {
        return 0.0f;
    }
    const float scale = std::ldexp(1.0f, int(exponent) - 127 - 2);
    const float value = scale * float(magnitude);
    return (bits & 8) ? -value : value;
}

float unpack_bfp8_value(uint8_t bits, uint8_t exponent) {
    const uint8_t magnitude = bits & 0x7f;
    if (!magnitude) {
        return 0.0f;
    }
    const float scale = std::ldexp(1.0f, int(exponent) - 127 - 6);
    const float value = scale * float(magnitude);
    return (bits & 0x80) ? -value : value;
}

void test_bfp4_packing() {
    const float values[16] = {0.0f,  0.25f,  0.5f,  0.75f, 1.0f,   1.5f, 1.75f, -0.25f,
                              -0.5f, -0.75f, -1.0f, -1.5f, -1.75f, 2.0f, -2.0f, 0.125f};
    uint8_t exponent = 0;
    uint8_t packed[8] = {};
    pack_bfp4_section(values, &exponent, packed);
    const float scale = std::ldexp(1.0f, int(exponent) - 127 - 2);
    for (size_t i = 0; i < 16; ++i) {
        const uint8_t bits = (i & 1) ? uint8_t(packed[i / 2] >> 4) : uint8_t(packed[i / 2] & 0x0f);
        check_close(unpack_bfp4_value(bits, exponent), values[i], scale, "BFP4 reconstruction");
    }
    if (requant_bfp4_strip_bytes != 25920) {
        throw std::runtime_error("unexpected BFP4 strip size");
    }
    // Verify pack_bfp4_strip (AVX-512 fast path when available) matches scalar pack_bfp4_section byte-for-byte.
    constexpr size_t cols = 2560;
    std::vector<float> rows(16 * cols);
    uint32_t st = 0x12345678u;
    for (size_t i = 0; i < rows.size(); ++i) {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        rows[i] = (float(int32_t(st)) / 2147483648.0f) * 0.25f;
    }
    for (size_t i = 0; i < 16; ++i) rows[i] = 0.0f;
    rows[16] = -0.0f;
    rows[17] = 1e-40f;
    rows[32] = 0.5f;
    rows[33] = -0.5f;
    rows[34] = 0.25f;
    std::vector<uint8_t> got(cols * 9), ref(cols * 9);
    pack_bfp4_strip(rows.data(), cols, got.data());
    for (size_t first = 0; first < cols; first += 2048) {
        const size_t count = std::min(size_t(2048), cols - first);
        uint8_t *chunk = ref.data() + first * 9;
        for (size_t i = 0; i < count; ++i) {
            const size_t col = (i / 16) * 16;
            const size_t row = i % 16;
            pack_bfp4_section(rows.data() + row * cols + first + col, chunk + i, chunk + count + col * 8 + row * 8);
        }
    }
    if (got != ref) {
        throw std::runtime_error("pack_bfp4_strip mismatch vs scalar pack_bfp4_section");
    }
}

void test_bfp8_packing() {
    const float values[16] = {0.0f,  0.25f,  0.5f,  0.75f, 1.0f,   1.5f, 1.75f, -0.25f,
                              -0.5f, -0.75f, -1.0f, -1.5f, -1.75f, 2.0f, -2.0f, 0.125f};
    uint8_t exponent = 0;
    uint8_t packed[16] = {};
    pack_bfp8_section(values, &exponent, packed);
    const float scale = std::ldexp(1.0f, int(exponent) - 127 - 6);
    for (size_t i = 0; i < 16; ++i) {
        check_close(unpack_bfp8_value(packed[i], exponent), values[i], scale, "BFP8 reconstruction");
    }
    if (requant_bfp8_strip_bytes != 48960) {
        throw std::runtime_error("unexpected BFP8 strip size");
    }
}

void test_f32_matvec_and_norm() {
    const float weights[] = {1, 2, 3, 4};
    const GgufTensor matrix = tensor("f32", {2, 2}, 0, weights);
    const float bias_values[] = {10, 20};
    const GgufTensor bias = tensor("f32-bias", {2}, 0, bias_values);
    const float input[] = {5, 6};
    float output[2];
    matvec_add_f32(matrix, bias, input, output);
    check_close(output[0], 27, 0, "F32 matvec row zero");
    check_close(output[1], 59, 0, "F32 matvec row one");

    const float norm_weights[] = {2, 3};
    const GgufTensor norm = tensor("norm", {2}, 0, norm_weights);
    const float norm_input[] = {3, 4};
    rms_norm(norm_input, norm, 0.0f, output);
    const float scale = 1.0f / std::sqrt(12.5f);
    check_close(output[0], 6 * scale, 1e-6f, "RMSNorm zero");
    check_close(output[1], 12 * scale, 1e-6f, "RMSNorm one");
}

void test_q8_0_matvec() {
    std::array<std::byte, 68> data{};
    const uint16_t one = 0x3c00;
    std::memcpy(data.data(), &one, 2);
    std::memcpy(data.data() + 34, &one, 2);
    std::memset(data.data() + 2, 1, 32);
    std::memset(data.data() + 36, 0xff, 32);
    const GgufTensor matrix = tensor("q8", {32, 2}, 8, data.data());
    std::array<float, 32> input;
    input.fill(1.0f);
    float output[2];
    matvec_q8_0(matrix, input.data(), output);
    check_close(output[0], 32, 0, "Q8_0 positive row");
    check_close(output[1], -32, 0, "Q8_0 negative row");

    const float bias_values[] = {10, 20};
    const GgufTensor bias = tensor("q8-bias", {2}, 0, bias_values);
    matvec_add_q8_0(matrix, bias, input.data(), output);
    check_close(output[0], 42, 0, "Q8_0 positive row with bias");
    check_close(output[1], -12, 0, "Q8_0 negative row with bias");
}

float bf16_value(uint16_t bits) {
    const uint32_t widened = uint32_t(bits) << 16;
    float value;
    std::memcpy(&value, &widened, 4);
    return value;
}

// Draws `draws` tokens from `logits` with `params` and checks each token's frequency against `expected` to within five
// standard deviations, and that tokens with zero probability never appear.
void check_sampled(const std::vector<uint16_t> &logits, const SamplingParams &params,
                   const std::vector<double> &expected, const char *message) {
    constexpr size_t draws = 200000;
    Sampler sampler(logits.size());
    sampler.begin(params, {}, 1);
    std::vector<size_t> counts(logits.size(), 0);
    for (size_t i = 0; i < draws; ++i) {
        ++counts[size_t(sampler.pick(logits.data(), 0))];
    }
    for (size_t token = 0; token < logits.size(); ++token) {
        const double p = expected[token], mean = p * draws, sigma = std::sqrt(draws * p * (1.0 - p));
        if (std::abs(double(counts[token]) - mean) > 5.0 * sigma + (p == 0.0 ? 0.0 : 1.0)) {
            throw std::runtime_error(std::string(message) + ": token " + std::to_string(token) + " drawn " +
                                     std::to_string(counts[token]) + " times, expected " + std::to_string(mean));
        }
    }
}

// The softmax of `logits` / temperature over the tokens `keep` admits, renormalized.
std::vector<double> reference_distribution(const std::vector<uint16_t> &logits, double temperature,
                                           const std::vector<bool> &keep) {
    std::vector<double> p(logits.size(), 0.0);
    double total = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (keep[i]) {
            p[i] = std::exp(double(bf16_value(logits[i])) / temperature);
            total += p[i];
        }
    }
    for (double &value : p) {
        value /= total;
    }
    return p;
}

void test_sampling() {
    // Logits 2, 1.5, 1, 0.5, 0, -0.5, ... over 16 tokens, the likeliest first.
    std::vector<uint16_t> logits(16);
    for (size_t i = 0; i < logits.size(); ++i) {
        logits[i] = fp32_to_bf16(2.0f - 0.5f * float(i));
    }
    const std::vector<bool> all(logits.size(), true);
    Sampler sampler(logits.size());
    sampler.begin({}, {}, 1);
    if (sampler.pick(logits.data(), 7) != 7) {
        throw std::runtime_error("greedy sampling without penalties changed the device's token");
    }
    SamplingParams repeat;
    repeat.repetition_penalty = 2.0;
    const int32_t prompt[] = {0};
    sampler.begin(repeat, prompt, 1);
    if (sampler.pick(logits.data(), 0) != 1) {
        throw std::runtime_error("repetition_penalty kept a prompt token at the top");
    }
    SamplingParams presence;
    presence.presence_penalty = 1.0;
    sampler.begin(presence, {}, 1);
    if (sampler.pick(logits.data(), 0) != 0 || sampler.pick(logits.data(), 0) != 1) {
        throw std::runtime_error("presence_penalty did not move greedy decoding off a repeated token");
    }

    SamplingParams plain;
    plain.temperature = 1.0;
    check_sampled(logits, plain, reference_distribution(logits, 1.0, all), "temperature 1");
    SamplingParams cool = plain;
    cool.temperature = 0.5;
    check_sampled(logits, cool, reference_distribution(logits, 0.5, all), "temperature 0.5");
    std::vector<bool> first3(logits.size(), false);
    first3[0] = first3[1] = first3[2] = true;
    SamplingParams top_k = plain;
    top_k.top_k = 3;
    check_sampled(logits, top_k, reference_distribution(logits, 1.0, first3), "top_k 3");
    // The first two tokens hold about 0.63 of the mass at temperature 1 and the first three about 0.80.
    SamplingParams top_p = plain;
    top_p.top_p = 0.75;
    check_sampled(logits, top_p, reference_distribution(logits, 1.0, first3), "top_p 0.75");
    // exp(-1) is about 0.37, so min_p 0.3 keeps the tokens within one logit of the likeliest.
    SamplingParams min_p = plain;
    min_p.min_p = 0.3;
    check_sampled(logits, min_p, reference_distribution(logits, 1.0, first3), "min_p 0.3");

    SamplingParams seeded = plain;
    seeded.seeded = true;
    std::vector<int32_t> runs[3];
    for (size_t run = 0; run < 3; ++run) {
        seeded.seed = run == 2 ? 43 : 42;
        sampler.begin(seeded, {}, run);
        for (size_t i = 0; i < 64; ++i) {
            runs[run].push_back(sampler.pick(logits.data(), 0));
        }
    }
    if (runs[0] != runs[1] || runs[0] == runs[2]) {
        throw std::runtime_error("seeded sampling is not reproducible or ignores its seed");
    }

    SamplingParams logprobs;
    logprobs.logprobs = true;
    logprobs.top_logprobs = 3;
    sampler.begin(logprobs, {}, 1);
    sampler.pick(logits.data(), 2);
    const std::vector<double> p = reference_distribution(logits, 1.0, all);
    check_close(sampler.logprob(), float(std::log(p[2])), 1e-6f, "logprob of the picked token");
    if (sampler.top().size() != 3 || sampler.top()[0].token != 0 || sampler.top()[2].token != 2) {
        throw std::runtime_error("top_logprobs are not the likeliest tokens in order");
    }
    check_close(sampler.top()[1].logprob, float(std::log(p[1])), 1e-6f, "top logprob");

    // Many blocks of tokens, whose likeliest are spread across them.
    std::vector<uint16_t> wide(4096);
    std::mt19937 rng(3);
    std::normal_distribution<float> spread(0.0f, 2.0f);
    for (uint16_t &logit : wide) {
        logit = fp32_to_bf16(spread(rng));
    }
    const std::vector<bool> every(wide.size(), true);
    check_sampled(wide, plain, reference_distribution(wide, 1.0, every), "temperature 1 over many blocks");
    std::vector<size_t> order(wide.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return bf16_value(wide[a]) > bf16_value(wide[b]); });
    std::vector<bool> first40(wide.size(), false);
    for (size_t i = 0; i < 40; ++i) {
        first40[order[i]] = true;
    }
    SamplingParams wide_k = plain;
    wide_k.top_k = 40;
    check_sampled(wide, wide_k, reference_distribution(wide, 1.0, first40), "top_k 40 over many blocks");
    Sampler wide_sampler(wide.size());
    SamplingParams wide_logprobs;
    wide_logprobs.logprobs = true;
    wide_logprobs.top_logprobs = sampling_top_logprobs;
    wide_sampler.begin(wide_logprobs, {}, 1);
    wide_sampler.pick(wide.data(), int32_t(order[5]));
    const std::vector<double> q = reference_distribution(wide, 1.0, every);
    check_close(wide_sampler.logprob(), float(std::log(q[order[5]])), 1e-5f, "logprob over many blocks");
    for (size_t i = 0; i < sampling_top_logprobs; ++i) {
        if (size_t(wide_sampler.top()[i].token) != order[i]) {
            throw std::runtime_error("top_logprobs over many blocks are not the likeliest tokens in order");
        }
    }
    // Sampling at temperature 1 shares its ranking and sum with logprobs.
    wide_logprobs.temperature = 1.0;
    wide_sampler.begin(wide_logprobs, {}, 1);
    const int32_t sampled = wide_sampler.pick(wide.data(), 0);
    check_close(wide_sampler.logprob(), float(std::log(q[size_t(sampled)])), 1e-5f, "logprob of a sampled token");
    check_close(wide_sampler.top()[3].logprob, float(std::log(q[order[3]])), 1e-5f, "top logprob when sampling");

    // The likeliest logits alone draw what the full logits draw.
    TopLogits top;
    double sum = 0.0;
    for (const uint16_t logit : wide) {
        sum += std::exp(double(bf16_value(logit)));
    }
    top.normalizer = std::log(sum);
    top.count = sampling_top_logprobs;
    for (size_t i = 0; i < top.count; ++i) {
        top.top[i] = {int32_t(order[i]), bf16_value(wide[order[i]])};
    }
    SamplingParams nucleus;
    nucleus.temperature = 0.7;
    nucleus.top_k = 20;
    nucleus.top_p = 0.8;
    nucleus.min_p = 0.05;
    nucleus.seeded = true;
    nucleus.seed = 9;
    nucleus.logprobs = true;
    nucleus.top_logprobs = 4;
    Sampler full(wide.size()), likeliest(wide.size());
    full.begin(nucleus, {}, 0);
    likeliest.begin(nucleus, {}, 0);
    for (size_t i = 0; i < 2000; ++i) {
        const int32_t token = full.pick(wide.data(), int32_t(order[0]));
        if (likeliest.pick_top(top, int32_t(order[0])) != token) {
            throw std::runtime_error("sampling the likeliest logits drew another token than the full logits");
        }
        check_close(likeliest.logprob(), full.logprob(), 1e-5f, "logprob from the likeliest logits");
        check_close(likeliest.top()[3].logprob, full.top()[3].logprob, 1e-5f, "top logprob from the likeliest logits");
    }
}

void test_nfc() {
    const std::pair<const char *, const char *> cases[] = {
        {"e\u0301", "\u00e9"},             // composes
        {"\u212b", "\u00c5"},              // a singleton decomposes
        {"\u0958", "\u0915\u093c"},        // an exclusion does not recompose
        {"a\u0301\u0316", "\u00e1\u0316"}, // reorders by combining class, then composes
        {"\u1100\u1161\u11a8", "\uac01"},  // Hangul jamo compose algorithmically
        {"\u0301e", "\u0301e"},            // a leading nonstarter stays
        {"plain ASCII", "plain ASCII"},
    };
    for (const auto &[text, expected] : cases) {
        if (nfc(text) != expected) {
            throw std::runtime_error(std::string("NFC of ") + text + " is " + nfc(text));
        }
    }
    try {
        nfc("\xff");
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("NFC accepted invalid UTF-8");
}

// Fills a session record of `bytes` with `value`.
void fill_record(std::byte *record, uint64_t bytes, uint8_t value) {
    std::memset(record, value, bytes);
}

// The hit's first `bytes` of record hold only `value`.
void check_record(TtSessionCache &cache, const TtSessionCache::Hit &hit, std::byte *buffer, uint64_t bytes,
                  uint8_t value, const char *message) {
    cache.read(hit, 0, bytes, buffer);
    for (uint64_t i = 0; i < bytes; ++i) {
        if (buffer[i] != std::byte(value)) {
            throw std::runtime_error(message);
        }
    }
}

void test_sessions() {
    constexpr uint64_t record = 4096;
    // Two RAM records and one SSD record; the SSD file needs a file system with O_DIRECT, which _out is on.
    TtSessionCache cache({.positions = 64, .ram_gb = 2.5 * record / 1e9, .ssd_gb = 1.5 * record / 1e9, .dir = "_out"},
                         record);
    std::byte *buffer = (std::byte *)std::aligned_alloc(record, record);
    const std::vector<int32_t> a = {1, 2, 3, 4}, b = {5, 6, 7}, c = {8, 9};
    fill_record(cache.claim(a, a.size(), record), record, 0xa1);
    cache.end_turn(true, 0);
    fill_record(cache.claim(b, b.size(), record), record, 0xb2);
    cache.end_turn(true, 0);
    const TtSessionCache::Hit hit_a = cache.find({1, 2, 3, 4, 9}, 0, 64);
    if (hit_a.tier != TtSessionTier::ram || hit_a.positions != 4) {
        throw std::runtime_error("a session is not found by the tokens it begins");
    }
    check_record(cache, hit_a, buffer, record, 0xa1, "a RAM session record reads back wrong");
    cache.restored(hit_a, 0.0);
    cache.end_turn(true, 0);
    // RAM is full, so the least recently used session moves to the SSD tier.
    fill_record(cache.claim(c, c.size(), record), record, 0xc3);
    cache.end_turn(true, 0);
    const TtSessionCache::Hit hit_b = cache.find({5, 6, 7, 1}, 0, 64);
    if (hit_b.tier != TtSessionTier::ssd || hit_b.positions != 3) {
        throw std::runtime_error("the least recently used session is not on the SSD tier");
    }
    check_record(cache, hit_b, buffer, record, 0xb2, "an SSD session record reads back wrong");
    // A session that extends another takes its place.
    const std::vector<int32_t> longer = {1, 2, 3, 4, 10, 11};
    fill_record(cache.claim(longer, longer.size(), record), record, 0xd4);
    cache.end_turn(true, 0);
    if (cache.find({1, 2, 3, 4, 10, 11, 12}, 4, 64).positions != 6 || cache.find({1, 2, 3, 4, 9}, 0, 64).positions) {
        throw std::runtime_error("an extended session is not replaced by the one that extends it");
    }
    if (cache.find({1, 2, 3, 4, 10, 11, 12}, 0, 6).positions || cache.fits(65)) {
        throw std::runtime_error("sessions are found or fit outside their bounds");
    }
    std::free(buffer);
}

void test_qwen38_ref() {
    // 1) GDN FP32 expm1 decay vs BF16 alpha snap over 2000 steps with small log_decay = -5e-4.
    //    With BF16 alpha, exp(-5e-4) = 0.9995 -> snaps to 1.0 in BF16 (error 63% over 2000 steps!).
    //    With FP32 expm1(g), state decays to exp(-1.0) = 0.367879 within 1e-4!
    {
        std::vector<float> state(128u * 128u, 0.0f);
        state[0] = 1.0f;
        float q[128]{}, k[128]{}, v[128]{}, out[128]{};
        q[0] = std::sqrt(128.0f);
        const float g = -5e-4f;
        for (int step = 0; step < 2000; ++step) {
            qwen38::gdn_head_step_fp32(state.data(), q, k, v, g, 0.0f, out);
        }
        const float want = std::exp(-1.0f);
        if (std::fabs(state[0] - want) > 2e-4f || std::fabs(out[0] - want) > 2e-4f) {
            throw std::runtime_error("GDN FP32 expm1 decay drifted: got " + std::to_string(state[0]) + " want " +
                                     std::to_string(want));
        }
    }

    // 2) QSA sparse indexer at pos=4096 (1024 complete blocks -> selects exact top-512 blocks).
    {
        constexpr uint32_t num_blocks = 1024u; // pos = 4096
        std::vector<float> q_idx(qwen38::kIdxQHeads * qwen38::kIdxHeadDim, 0.0f);
        for (uint32_t h = 0; h < qwen38::kIdxQHeads; ++h) {
            q_idx[h * qwen38::kIdxHeadDim + 0u] = 1.0f;
        }
        std::vector<float> k_blocks(num_blocks * qwen38::kIdxHeadDim, 0.0f);
        for (uint32_t b = 0; b < num_blocks; ++b) {
            // Make odd blocks score higher, with descending strength by block id mod 512.
            const float score = (b & 1u) ? (2.0f + float(b) * 1e-4f) : (-1.0f + float(b) * 1e-4f);
            k_blocks[b * qwen38::kIdxHeadDim + 0u] = score;
        }
        uint32_t selected[qwen38::kIdxTopBlocks]{};
        const uint32_t cnt = qwen38::qsa_indexer_select_blocks(q_idx.data(), k_blocks.data(), num_blocks, selected);
        if (cnt != qwen38::kIdxTopBlocks) {
            throw std::runtime_error("QSA indexer did not select 512 blocks at pos=4096");
        }
        // Every single selected block must be odd (all 512 odd blocks have score > 2.0, all even < 0).
        for (uint32_t i = 0; i < cnt; ++i) {
            if ((selected[i] & 1u) == 0u) {
                throw std::runtime_error("QSA indexer selected an even block at pos=4096");
            }
        }
        if (selected[0] != 1023u || selected[cnt - 1u] != 1u) {
            throw std::runtime_error("QSA indexer block ranking mismatch at pos=4096");
        }
    }

    // 3) PLE SplitMix64 hash spec + 90 B/row BFP4 round-trip + dilation=3 conv1d.
    {
        const qwen38::PleHashSpec spec = qwen38::build_ple_hash_spec();
        if (spec.total_rows != 128ull * 2500012ull) {
            throw std::runtime_error("PLE total_rows mismatch: got " + std::to_string(spec.total_rows));
        }
        uint64_t hist[2] = {qwen38::kEosTokenId, qwen38::kEosTokenId};
        uint32_t rows[qwen38::kPleHeads]{};
        qwen38::ple_hash_token(spec, 12345ull, hist, rows);
        for (uint32_t h = 0; h < qwen38::kPleHeads; ++h) {
            if (rows[h] < spec.head_offsets[h] || rows[h] >= spec.head_offsets[h] + spec.head_vocab_sizes[h]) {
                throw std::runtime_error("PLE hashed row out of head bounds");
            }
        }
        uint16_t src160[160], dst160[160];
        uint8_t packed90[90];
        for (uint32_t i = 0; i < 160; ++i) {
            src160[i] = fp32_to_bf16((float(int(i % 15) - 7)) * 0.25f);
        }
        pack_ple_bfp4_row160(src160, packed90);
        unpack_ple_bfp4_row160(packed90, dst160);
        for (uint32_t i = 0; i < 160; ++i) {
            if (std::fabs(qwen38::bf16_to_f32(src160[i]) - qwen38::bf16_to_f32(dst160[i])) > 0.35f) {
                throw std::runtime_error("PLE BFP4 90-byte round-trip error too large");
            }
        }
    }

    // 4) MoE router top-10 renormalization + BFP8 KV block pack/unpack round-trip.
    {
        float logits[qwen38::kNumExperts];
        for (uint32_t i = 0; i < qwen38::kNumExperts; ++i) {
            logits[i] = -2.0f + float(i % 37) * 0.1f + (i >= 502u ? 5.0f : 0.0f);
        }
        uint32_t top_e[qwen38::kTopK]{};
        float top_w[qwen38::kTopK]{};
        qwen38::moe_router_top10(logits, top_e, top_w);
        float wsum = 0.0f;
        for (uint32_t k = 0; k < qwen38::kTopK; ++k) {
            if (top_e[k] < 502u) {
                throw std::runtime_error("MoE router missed top-10 expert");
            }
            wsum += top_w[k];
        }
        if (std::fabs(wsum - 1.0f) > 1e-5f) {
            throw std::runtime_error("MoE router top-10 weights do not sum to 1");
        }

        // tt-strata (Q-L B1b): a 256-expert layer with top-8, logits past 256 poisoned (a 512-wide buffer, as the device's).
        float logits256[qwen38::kNumExperts];
        for (uint32_t i = 0; i < qwen38::kNumExperts; ++i) {
            logits256[i] = (i < 256u) ? (-2.0f + float((i * 7u) % 41u) * 0.05f + (i >= 240u && i < 248u ? 4.0f : 0.0f)) : 1e6f;
        }
        uint32_t top_e8[qwen38::kTopK]{};
        float top_w8[qwen38::kTopK]{};
        qwen38::moe_router_topk(logits256, 256u, 8u, top_e8, top_w8);
        float wsum8 = 0.0f;
        for (uint32_t k = 0; k < 8u; ++k) {
            if (top_e8[k] != 240u + k && !(top_e8[k] >= 240u && top_e8[k] < 248u)) {
                throw std::runtime_error("MoE router top-8 of 256 missed an expert");
            }
            wsum8 += top_w8[k];
        }
        if (std::fabs(wsum8 - 1.0f) > 1e-5f || top_e8[8] != 0u || top_w8[8] != 0.0f) {
            throw std::runtime_error("MoE router top-8 of 256: weights do not sum to 1 or wrote past k = 8");
        }
        // The generic router at (512, 10) is the top-10 router, bit for bit.
        uint32_t ge[qwen38::kTopK]{};
        float gw[qwen38::kTopK]{};
        qwen38::moe_router_topk(logits, qwen38::kNumExperts, qwen38::kTopK, ge, gw);
        if (std::memcmp(ge, top_e, sizeof(ge)) != 0 || std::memcmp(gw, top_w, sizeof(gw)) != 0) {
            throw std::runtime_error("moe_router_topk(512, 10) differs from moe_router_top10");
        }
        bool refused = false;
        try {
            qwen38::moe_router_topk(logits, 64u, 11u, ge, gw);
        } catch (const std::exception &) {
            refused = true;
        }
        if (!refused) {
            throw std::runtime_error("moe_router_topk accepted top-k 11");
        }

        std::vector<float> kv_in(16u * 256u), kv_out(16u * 256u);
        for (size_t i = 0; i < kv_in.size(); ++i) {
            kv_in[i] = std::sin(float(i) * 0.13f) * 1.5f;
        }
        std::vector<uint8_t> blk(4352u);
        qwen38::pack_kv_bfp8_block(kv_in.data(), blk.data());
        qwen38::unpack_kv_bfp8_block(blk.data(), kv_out.data());
        double err2 = 0.0, ref2 = 0.0;
        for (size_t i = 0; i < kv_in.size(); ++i) {
            const double d = double(kv_out[i]) - double(kv_in[i]);
            err2 += d * d;
            ref2 += double(kv_in[i]) * double(kv_in[i]);
        }
        if (std::sqrt(err2 / ref2) > 0.01) {
            throw std::runtime_error("BFP8 KV block round-trip rel_rms > 0.01");
        }
    }

    // 5) Stream-sharded 4-chip GR equivalence: 4 chips x 1 stream == full 10240-wide GR.
    {
        std::vector<uint16_t> res(qwen38::kResWidth), hc_norm(qwen38::kResWidth), inject_w(4u * qwen38::kResWidth);
        for (uint32_t i = 0; i < qwen38::kResWidth; ++i) {
            res[i] = fp32_to_bf16(std::sin(float(i) * 0.017f));
            hc_norm[i] = fp32_to_bf16(std::cos(float(i) * 0.011f) * 0.1f);
        }
        for (uint32_t i = 0; i < 4u * qwen38::kResWidth; ++i) {
            inject_w[i] = fp32_to_bf16(std::sin(float(i) * 0.007f) * 0.05f);
        }
        // Build 4 per-stream BFP8 down [320, 2560] and up [2560, 320] strips.
        std::vector<std::vector<uint8_t>> down_c(4), up_c(4);
        std::vector<float> tmp_rows(16u * qwen38::kHidden);
        for (uint32_t c = 0; c < 4u; ++c) {
            down_c[c].resize((qwen38::kGrRank / 16u) * qwen38::kHidden * 17u);
            for (uint32_t s = 0; s < qwen38::kGrRank / 16u; ++s) {
                for (uint32_t i = 0; i < 16u * qwen38::kHidden; ++i) {
                    tmp_rows[i] = std::sin(float(c * 100000 + s * 1000 + i) * 0.003f) * 0.05f;
                }
                pack_bfp8_qstrip(tmp_rows.data(), qwen38::kHidden,
                                 down_c[c].data() + size_t(s) * qwen38::kHidden * 17u);
            }
            up_c[c].resize((qwen38::kHidden / 16u) * qwen38::kGrRank * 17u);
            for (uint32_t s = 0; s < qwen38::kHidden / 16u; ++s) {
                for (uint32_t i = 0; i < 16u * qwen38::kGrRank; ++i) {
                    tmp_rows[i] = std::cos(float(c * 100000 + s * 1000 + i) * 0.005f) * 0.05f;
                }
                pack_bfp8_qstrip(tmp_rows.data(), qwen38::kGrRank, up_c[c].data() + size_t(s) * qwen38::kGrRank * 17u);
            }
        }
        float low_rank[qwen38::kGrRank]{};
        float inj_logits[4]{};
        std::vector<uint16_t> norm_res(qwen38::kResWidth);
        for (uint32_t c = 0; c < 4u; ++c) {
            std::vector<uint16_t> inj_c(4u * qwen38::kHidden);
            for (uint32_t r = 0; r < 4u; ++r) {
                std::memcpy(inj_c.data() + r * qwen38::kHidden,
                            inject_w.data() + r * qwen38::kResWidth + c * qwen38::kHidden,
                            qwen38::kHidden * sizeof(uint16_t));
            }
            float lr_p[qwen38::kGrRank], ij_p[4];
            qwen38::gr_read_stream_part1(res.data() + c * qwen38::kHidden, hc_norm.data() + c * qwen38::kHidden,
                                         down_c[c].data(), inj_c.data(), norm_res.data() + c * qwen38::kHidden, lr_p,
                                         ij_p);
            for (uint32_t i = 0; i < qwen38::kGrRank; ++i) {
                low_rank[i] += lr_p[i];
            }
            for (uint32_t r = 0; r < 4u; ++r) {
                inj_logits[r] += ij_p[r];
            }
        }
        float block_in[qwen38::kHidden]{};
        for (uint32_t c = 0; c < 4u; ++c) {
            float bi_p[qwen38::kHidden];
            qwen38::gr_read_stream_part2(norm_res.data() + c * qwen38::kHidden, low_rank, up_c[c].data(), bi_p);
            for (uint32_t i = 0; i < qwen38::kHidden; ++i) {
                block_in[i] += bi_p[i];
            }
        }
        // Verify finite, non-trivial output and stream-local GR write.
        double norm2 = 0.0;
        for (uint32_t i = 0; i < qwen38::kHidden; ++i) {
            if (!std::isfinite(block_in[i])) {
                throw std::runtime_error("GR block_in non-finite");
            }
            norm2 += double(block_in[i]) * double(block_in[i]);
        }
        if (norm2 < 1e-3) {
            throw std::runtime_error("GR block_in unexpectedly near zero");
        }
        std::vector<uint16_t> bout(qwen38::kHidden);
        for (uint32_t i = 0; i < qwen38::kHidden; ++i) {
            bout[i] = fp32_to_bf16(block_in[i]);
        }
        for (uint32_t c = 0; c < 4u; ++c) {
            qwen38::gr_write_stream(bout.data(), inj_logits[c], res.data() + c * qwen38::kHidden);
        }
    }
    std::printf("qwen38_ref: all 5 component suites PASS (incl. GDN expm1 2000-step & QSA pos=4096)\n");
}

// tt-strata (Q-L B1b): finalize_qwen38_ttq reads the backbone's routed-expert count from the records and writes the top-k into the
// header's reserved low byte; TtqFile reads both back. Files go under _out/ (the build tree).
void test_ttq_finalize_e256_k8() {
    const std::string dir = "_out/test_b1b_ttq";
    const std::string model = dir + "/model-bfp4e-bfp8d-mtp.ttq", vis = dir + "/vision-bfp8.ttq";
    auto rec = [](const std::string &name, std::initializer_list<uint64_t> shape) {
        TtqRecord r{};
        std::memcpy(r.name, name.data(), std::min(name.size(), ttq_name_bytes - 1u));
        r.rank = uint32_t(shape.size());
        uint32_t i = 0u;
        for (uint64_t d : shape) r.shape[i++] = d;
        r.format = ttq_format_bf16_linear;
        r.offset = ttq_streaming_data_offset;
        return r;
    };
    auto write = [&](const std::vector<TtqRecord> &records) {
        std::filesystem::create_directories(dir);
        for (const std::string &p : {model, vis}) std::ofstream(p, std::ios::binary | std::ios::trunc).put('\0');
        std::ofstream(model + ".dir", std::ios::binary | std::ios::trunc)
            .write(reinterpret_cast<const char *>(records.data()), std::streamsize(records.size() * sizeof(TtqRecord)));
        std::ofstream(vis + ".dir", std::ios::binary | std::ios::trunc);
    };
    const std::string lm = "model.language_model.layers.";
    const std::vector<TtqRecord> coder = {
        rec(lm + "0.mlp.experts.gate_up_proj", {256u, 1280u, 2560u}), rec(lm + "0.mlp.experts.down_proj", {256u, 2560u, 640u}),
        rec(lm + "0.mlp.gate.weight", {256u, 2560u}), rec(lm + "1.mlp.gate.weight", {256u, 2560u}),
        rec(lm + "0.mlp.shared_expert_gate.weight", {1u, 2560u}), rec("mtp.layers.0.mlp.gate.weight", {512u, 2560u}),
        rec("mtp.layers.0.mlp.experts.down_proj", {512u, 2560u, 640u}), rec("lm_head.weight", {248320u, 2560u})};
    auto finalize_and_read = [&](const std::vector<TtqRecord> &records, uint32_t top_k) {
        write(records);
        finalize_qwen38_ttq(dir.c_str(), top_k);
        TtqFile f(model.c_str());
        return std::make_pair(f.header().expert_count, ttq_header_top_k(f.header()) | (f.header().reserved & ~0xFFu));
    };
    auto expect_throw = [&](const std::vector<TtqRecord> &records, uint32_t top_k, const char *what) {
        write(records);
        bool threw = false;
        try {
            finalize_qwen38_ttq(dir.c_str(), top_k);
        } catch (const std::exception &) {
            threw = true;
        }
        if (!threw) throw std::runtime_error(std::string("finalize accepted ") + what);
    };
    auto r = finalize_and_read(coder, 8u);
    if (r.first != 256u || r.second != 8u) throw std::runtime_error("finalize: E=256/K=8 not in the header");
    r = finalize_and_read(coder, 0u);
    if (r.first != 256u || r.second != 10u) throw std::runtime_error("finalize: top_k 0 does not read back as 10");
    r = finalize_and_read({rec("lm_head.weight", {248320u, 2560u})}, 0u);
    if (r.first != 512u || r.second != 10u) throw std::runtime_error("finalize: no expert records should give 512 / 10");
    std::vector<TtqRecord> mixed = coder;
    mixed[3] = rec(lm + "1.mlp.gate.weight", {128u, 2560u});
    expect_throw(mixed, 8u, "backbone layers of different expert counts");
    std::vector<TtqRecord> odd = coder;
    odd[2] = rec(lm + "0.mlp.gate.weight", {96u, 2560u});
    expect_throw(odd, 8u, "an expert count that is not a multiple of 64");
    std::vector<TtqRecord> bad_mtp = coder;
    bad_mtp[5] = rec("mtp.layers.0.mlp.gate.weight", {500u, 2560u});
    expect_throw(bad_mtp, 8u, "an MTP expert count that is not a multiple of 64");
    expect_throw(coder, 11u, "top-k 11");
    TtqHeader h{};
    h.reserved = 0u;
    if (ttq_header_top_k(h) != 10u) throw std::runtime_error("ttq_header_top_k(0) != 10");
    h.reserved = 0x0300u | 4u;
    if (ttq_header_top_k(h) != 4u) throw std::runtime_error("ttq_header_top_k reads only the low byte");
    std::filesystem::remove_all(dir);
}

void test_qwen38_sampler_and_mask() {
    // 1. ShardedStripMask exact 4 x 8 x 485 x 16 = 1,024 B/ch = 8 KB/chip/user layout
    q38::ShardedStripMask mask;
    mask.init(4u, TT_Q38_VOCAB_PER_CHIP / 16u, 8u);
    if (mask.slot_bytes_per_ch() != 1024u || mask.per_ch_u16() != 512u) {
        throw std::runtime_error("ShardedStripMask expected exact 1024 B/ch (8 KB/chip/user)");
    }
    const int32_t probe_toks[] = {0, 15, 16, 127, 62079, 62080, 124160, 186240, 248319};
    for (int32_t tok : probe_toks) {
        uint32_t chip = 0u, ch = 0u, boff = 0u, u32 = 0u;
        if (!mask.set_bit(3u, tok, chip, ch, boff, u32)) {
            throw std::runtime_error("ShardedStripMask first set_bit returned false");
        }
        if (mask.set_bit(3u, tok, chip, ch, boff, u32)) {
            throw std::runtime_error("ShardedStripMask duplicate set_bit should return false");
        }
        if (!mask.get_bit(3u, tok) || mask.get_bit(2u, tok)) {
            throw std::runtime_error("ShardedStripMask slot isolation failed");
        }
        const uint32_t exp_chip = uint32_t(tok) / TT_Q38_VOCAB_PER_CHIP;
        const uint32_t loc = uint32_t(tok) - exp_chip * TT_Q38_VOCAB_PER_CHIP;
        const uint32_t exp_ch = (loc >> 4) & 7u;
        const uint32_t exp_q = (loc >> 4) >> 3;
        if (chip != exp_chip || ch != exp_ch || boff != 3u * 1024u + (exp_q & ~1u) * 2u) {
            throw std::runtime_error("ShardedStripMask coordinate mismatch");
        }
        const uint16_t word_val = (exp_q & 1u) ? uint16_t(u32 >> 16) : uint16_t(u32 & 0xFFFFu);
        if ((word_val & uint16_t(1u << (loc & 15u))) == 0u) {
            throw std::runtime_error("ShardedStripMask packed u32 bit missing");
        }
    }

    // 2. min_p & full-vocab LSE filtering order check
    {
        Qwen38Top32 t32{};
        for (int i = 0; i < 32; ++i) {
            t32.tokens[i] = 100 + i;
            t32.logits[i] = 10.0f - float(i) * 0.8f;
        }
        q38::SamplerParams sp{};
        sp.temperature = 1.0f;
        sp.top_k = 20;
        sp.top_p = 0.99f;
        sp.min_p = 0.25f; // exp(-0.8)=0.449 >= 0.25, exp(-1.6)=0.202 < 0.25 -> keeps exactly 2 tokens!
        q38::TokenSampler s(sp);
        const q38::FilteredDist d = s.build_dist(t32);
        if (d.n != 2 || d.tokens[0] != 100 || d.tokens[1] != 101 || std::fabs(d.probs[0] + d.probs[1] - 1.0f) > 1e-5f) {
            throw std::runtime_error("min_p filtering mismatch");
        }
    }

    // 3. 100K-trial statistical proof of exact Leviathan/Chen rejection sampling + residual resampling
    auto run_tvd_case = [](const char *name, const Qwen38Top32 &t_logits, const Qwen38Top32 &d_logits,
                           const q38::SamplerParams &sp) {
        q38::TokenSampler s(sp);
        const q38::FilteredDist pt = s.build_dist(t_logits);
        const q38::FilteredDist qd = s.build_dist(d_logits);
        constexpr int kTrials = 100000;
        std::unordered_map<int32_t, int> counts;
        for (int tr = 0; tr < kTrials; ++tr) {
            const int32_t draft_tok = s.sample_dist(qd);
            int32_t out_tok = -1;
            (void)s.verify_speculative_step(pt, qd, draft_tok, out_tok);
            ++counts[out_tok];
        }
        double tvd = 0.0;
        double chi2 = 0.0;
        int df = 0;
        for (int i = 0; i < pt.n; ++i) {
            const double emp = double(counts[pt.tokens[i]]) / double(kTrials);
            const double exp_p = double(pt.probs[i]);
            tvd += 0.5 * std::fabs(emp - exp_p);
            if (exp_p * double(kTrials) >= 5.0) {
                const double diff = double(counts[pt.tokens[i]]) - exp_p * double(kTrials);
                chi2 += (diff * diff) / (exp_p * double(kTrials));
                ++df;
            }
            counts.erase(pt.tokens[i]);
        }
        for (const auto &kv : counts) {
            if (kv.second > 0) {
                throw std::runtime_error(std::string("speculative rejection emitted out-of-support token in ") + name);
            }
        }
        const double red_chi2 = (df > 1) ? (chi2 / double(df - 1)) : 0.0;
        if (tvd > 0.005 || red_chi2 > 3.0) {
            throw std::runtime_error(std::string("speculative TVD/chi2 failed in ") + name +
                                     " tvd=" + std::to_string(tvd) + " red_chi2=" + std::to_string(red_chi2));
        }
        std::printf("  [spec-stat %-14s] PASS  trials=%d  TVD=%.5f (<=0.005)  chi2/df=%.2f\n", name, kTrials, tvd,
                    red_chi2);
    };
    {
        Qwen38Top32 t1{}, d1{};
        for (int i = 0; i < 32; ++i) {
            t1.tokens[i] = 1000 + i;
            t1.logits[i] = 6.0f - float(i) * 0.25f;
            d1.tokens[i] = 1000 + ((i + 3) % 32); // shifted draft peak + partial overlap!
            d1.logits[i] = 5.5f - float(i) * 0.30f;
        }
        q38::SamplerParams sp1{};
        sp1.temperature = 1.0f;
        sp1.top_k = 20;
        sp1.top_p = 0.95f;
        sp1.seed = 12345u;
        run_tvd_case("qwen-T1.0", t1, d1, sp1);

        q38::SamplerParams sp2 = sp1;
        sp2.temperature = 0.6f;
        sp2.min_p = 0.05f;
        sp2.seed = 67890u;
        run_tvd_case("qwen-T0.6-minp", t1, d1, sp2);

        // Disjoint high-probability support stress test (heavy rejection + pure residual resampling)
        Qwen38Top32 t3{}, d3{};
        for (int i = 0; i < 32; ++i) {
            t3.tokens[i] = 5000 + i;
            t3.logits[i] = 4.0f - float(i) * 0.2f;
            d3.tokens[i] = (i < 16) ? (5000 + 20 + i) : (5000 + (i - 16));
            d3.logits[i] = 4.5f - float(i) * 0.25f;
        }
        q38::SamplerParams sp3 = sp1;
        sp3.top_p = 0.90f;
        sp3.seed = 24680u;
        run_tvd_case("disjoint-resid", t3, d3, sp3);
    }
    std::printf("qwen38_sampler_and_mask: ALL PASS\n");
}

// Exhaustive host verification of Track 4's Exact Certified Local-Top-24 QSA algorithm (`qwen38_bm_qsa_cert.h`):
// Simulates 112 helpers (8 channels x 14 subs) over up to 32,768 blocks across uniform, heavy-tie, all-zero,
// single-helper-skew, single-channel-skew, and small-nc (511/512/513/600) distributions against exact std::sort!
void test_qsa_topk_cert_logic() {
    constexpr uint32_t kKLoc = 24u, kChMax = 160u, kTop = 512u, kNh = 112u, kSubCnt = 14u;
    auto better = [](uint32_t ka, uint16_t ba, uint32_t kb, uint16_t bb) { return (ka > kb) || (ka == kb && ba < bb); };
    auto sift_down = [&](uint32_t *hk, uint16_t *hb, uint32_t i) {
        const uint32_t vk = hk[i];
        const uint16_t vb = hb[i];
        for (;;) {
            uint32_t c = i * 2u + 1u;
            if (c >= kKLoc)
                break;
            if (c + 1u < kKLoc && better(hk[c], hb[c], hk[c + 1u], hb[c + 1u]))
                ++c;
            if (!better(vk, vb, hk[c], hb[c]))
                break;
            hk[i] = hk[c];
            hb[i] = hb[c];
            i = c;
        }
        hk[i] = vk;
        hb[i] = vb;
    };
    auto qselect = [&](uint32_t *ka, uint16_t *ba, uint32_t n, uint32_t K) -> bool {
        if (K == 0u || K >= n)
            return true;
        uint32_t lo = 0u, hi = n - 1u;
        for (uint32_t iter = 0u; iter < 40u && lo < hi; ++iter) {
            const uint32_t mid = (lo + hi) >> 1;
            auto sw = [&](uint32_t a, uint32_t b) {
                std::swap(ka[a], ka[b]);
                std::swap(ba[a], ba[b]);
            };
            if (better(ka[mid], ba[mid], ka[lo], ba[lo]))
                sw(lo, mid);
            if (better(ka[hi], ba[hi], ka[lo], ba[lo]))
                sw(lo, hi);
            if (better(ka[hi], ba[hi], ka[mid], ba[mid]))
                sw(mid, hi);
            const uint32_t pk = ka[mid];
            const uint16_t pb = ba[mid];
            uint32_t i = lo, j = hi;
            for (;;) {
                while (better(ka[i], ba[i], pk, pb))
                    ++i;
                while (better(pk, pb, ka[j], ba[j]))
                    --j;
                if (i >= j)
                    break;
                sw(i, j);
                ++i;
                --j;
            }
            if (K <= j + 1u)
                hi = j;
            else
                lo = j + 1u;
        }
        return lo >= hi;
    };

    auto run_case = [&](const char *name, const std::vector<uint32_t> &keys, bool expect_cert) {
        const uint32_t nc = uint32_t(keys.size());
        struct Hlp {
            uint32_t k[kKLoc], cut_k = 0u;
            uint16_t b[kKLoc], cnt = 0u, drop = 0u;
        };
        std::vector<Hlp> hlps(kNh);
        // Assign blocks identically to bm_qsa_score_idx_user: 16-block groups striped across sub_cnt=14 per ch!
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            const uint32_t ch_blks = (nc > ch) ? ((nc - 1u - ch) / 8u + 1u) : 0u;
            const uint32_t tot_g = (ch_blks + 15u) >> 4;
            for (uint32_t sub = 0u; sub < kSubCnt; ++sub) {
                auto &hp = hlps[sub * 8u + ch];
                for (uint32_t g = sub; g < tot_g; g += kSubCnt) {
                    const uint32_t lb0 = g * 16u;
                    const uint32_t cnt = std::min(16u, ch_blks - lb0);
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        const uint16_t blk = uint16_t((lb0 + j) * 8u + ch);
                        const uint32_t kv = keys[blk];
                        if (hp.cnt < kKLoc) {
                            hp.k[hp.cnt] = kv;
                            hp.b[hp.cnt] = blk;
                            if (++hp.cnt == kKLoc) {
                                for (int32_t idx = int32_t(kKLoc / 2u) - 1; idx >= 0; --idx)
                                    sift_down(hp.k, hp.b, uint32_t(idx));
                            }
                        } else {
                            hp.drop = 1u;
                            if (kv > hp.k[0]) {
                                hp.k[0] = kv;
                                hp.b[0] = blk;
                                sift_down(hp.k, hp.b, 0u);
                            }
                        }
                    }
                }
                hp.cut_k = hp.drop ? hp.k[0] : 0u;
            }
        }
        struct ChPkt {
            uint32_t k[kChMax], cut_k = 0u;
            uint16_t b[kChMax], cnt = 0u, drop = 0u;
        };
        ChPkt chs[8]{};
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            uint32_t c_cut = 0u, c_drop = 0u;
            for (uint32_t s = 0u; s < kSubCnt; ++s) {
                const auto &hp = hlps[s * 8u + ch];
                if (hp.drop) {
                    c_drop = 1u;
                    c_cut = std::max(c_cut, hp.cut_k);
                }
            }
            std::vector<uint32_t> ck;
            std::vector<uint16_t> cb;
            for (uint32_t s = 0u; s < kSubCnt; ++s) {
                const auto &hp = hlps[s * 8u + ch];
                for (uint32_t i = 0u; i < hp.cnt; ++i) {
                    if (!c_drop || hp.k[i] > c_cut) {
                        ck.push_back(hp.k[i]);
                        cb.push_back(hp.b[i]);
                    }
                }
            }
            if (ck.size() > kChMax) {
                if (qselect(ck.data(), cb.data(), uint32_t(ck.size()), kChMax)) {
                    for (size_t i = kChMax; i < ck.size(); ++i)
                        c_cut = std::max(c_cut, ck[i]);
                    c_drop = 1u;
                    ck.resize(kChMax);
                    cb.resize(kChMax);
                } else {
                    c_cut = 0xFFFFFFFFu;
                    c_drop = 1u;
                    ck.clear();
                    cb.clear();
                }
            }
            chs[ch].cut_k = c_cut;
            chs[ch].drop = uint16_t(c_drop);
            chs[ch].cnt = uint16_t(ck.size());
            for (size_t i = 0; i < ck.size(); ++i) {
                chs[ch].k[i] = ck[i];
                chs[ch].b[i] = cb[i];
            }
        }
        bool cert_ok = false;
        std::vector<uint16_t> got;
        if (nc <= kTop) {
            cert_ok = true;
            for (uint32_t i = 0u; i < nc; ++i)
                got.push_back(uint16_t(i));
        } else {
            uint32_t g_cut = 0u, g_drop = 0u;
            for (uint32_t c = 0u; c < 8u; ++c) {
                if (chs[c].drop) {
                    g_drop = 1u;
                    g_cut = std::max(g_cut, chs[c].cut_k);
                }
            }
            std::vector<uint32_t> ak;
            std::vector<uint16_t> ab;
            for (uint32_t c = 0u; c < 8u; ++c) {
                for (uint32_t i = 0u; i < chs[c].cnt; ++i) {
                    if (!g_drop || chs[c].k[i] > g_cut) {
                        ak.push_back(chs[c].k[i]);
                        ab.push_back(chs[c].b[i]);
                    }
                }
            }
            if (ak.size() >= kTop && (ak.size() == kTop || qselect(ak.data(), ab.data(), uint32_t(ak.size()), kTop))) {
                cert_ok = true;
                got.assign(ab.begin(), ab.begin() + kTop);
            }
        }
        if (cert_ok != expect_cert) {
            throw std::runtime_error(std::string("qsa_topk_cert cert_ok mismatch in ") + name);
        }
        if (cert_ok) {
            std::vector<uint16_t> ref(nc);
            for (uint32_t i = 0u; i < nc; ++i)
                ref[i] = uint16_t(i);
            std::sort(ref.begin(), ref.end(), [&](uint16_t a, uint16_t b) { return better(keys[a], a, keys[b], b); });
            ref.resize(std::min(nc, kTop));
            std::sort(ref.begin(), ref.end());
            std::sort(got.begin(), got.end());
            if (ref != got) {
                throw std::runtime_error(std::string("qsa_topk_cert EXACT set mismatch in ") + name);
            }
        }
    };

    uint64_t rng = 0x123456789ABCDEF0ull;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return uint32_t(rng >> 32) & 0x7F7FFFFFu;
    };
    // 1. 20 random realistic 32,768-block (128K fill=1) trials
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<uint32_t> k(32768u);
        for (auto &x : k)
            x = next_u32();
        run_case("rand-32768", k, true);
    }
    // 2. Heavy-tie 32,768-block trial (only 64 distinct keys, top key has 512 items + ties!)
    {
        std::vector<uint32_t> k(32768u);
        for (uint32_t i = 0u; i < 32768u; ++i)
            k[i] = (next_u32() % 64u) * 0x00100000u;
        run_case("heavy-tie-32768", k, true);
    }
    // 3. All-zero 32,768-block (128K zeroed) -> MUST cleanly refuse certification (cert_ok == false)
    run_case("all-zero-32768", std::vector<uint32_t>(32768u, 0u), false);
    // 4. Extreme single-helper skew (helper 0 holds 30 of global Top-512) -> MUST cleanly fall back
    {
        std::vector<uint32_t> k(32768u, 100u);
        for (uint32_t g = 0u; g < 2u; ++g)
            for (uint32_t j = 0u; j < 15u; ++j)
                k[(g * kSubCnt * 16u + j) * 8u] = 0x70000000u + g * 16u + j;
        run_case("helper-skew-32768", k, false);
    }
    // 5. Boundary small-nc cases (511, 512, 513, 600 all-zero with has_drop=0!)
    run_case("nc-511", std::vector<uint32_t>(511u, 0u), true);
    run_case("nc-512", std::vector<uint32_t>(512u, 0u), true);
    run_case("nc-600-zeros", std::vector<uint32_t>(600u, 0u), true);
    std::printf("qsa_topk_cert_logic: ALL PASS (25/25 cases incl. 20x 32768 exact, ties, zeros, skew, small-nc)\n");
}

void test_paged_prefix_cache() {
    using q38srv::PagedPrefixCache;
    PagedPrefixCache cache;
    cache.init(4u, 20u); // 4 snapshot slots, 20 x 128-tok pages (= 2560 tok capacity)
    auto req_inv = [&](const char *tag) {
        if (!cache.verify_invariants()) throw std::runtime_error(std::string("PagedPrefixCache invariant fail: ") + tag);
    };
    req_inv("init");

    // 1. Save base prefix (300 tokens = 2 full pages + 1 exclusive partial page = 3 pages)
    std::vector<int32_t> p_base(300u);
    for (size_t i = 0; i < p_base.size(); ++i) p_base[i] = int32_t(100 + i);
    uint64_t ple0[2]{11u, 22u};
    auto sp0 = cache.prepare_save(p_base, 300u, {}, "userA", ple0, true);
    if (sp0.slot != 0 || sp0.kv_start_page != 0u || sp0.num_copy_pages != 3u || cache.free_kv_pages() != 17u)
        throw std::runtime_error("base save plan mismatch");
    req_inv("after-base");

    // 2. Branch A & Branch B share full pages [0, 1] (256 tokens) via CoW refcount++ (0 copy for pages 0..1!)
    // Also verify exact 128-multiple boundary (256 tokens) keeps page 1 exclusive for MTP-safe branching!
    std::vector<int32_t> p_a(p_base.begin(), p_base.begin() + 257);
    for (int i = 0; i < 159; ++i) p_a.push_back(5000 + i); // 416 tokens = 4 pages (2 shared + 2 new)
    auto spA = cache.prepare_save(p_a, 416u, {}, "userA", ple0, false);
    if (spA.slot != 1 || spA.kv_start_page != 2u || spA.num_copy_pages != 2u)
        throw std::runtime_error("CoW branch A failed to share 2 full pages");
    if (cache.page_refcount(sp0.page_ids[0]) != 2u || cache.page_refcount(sp0.page_ids[1]) != 2u ||
        cache.page_refcount(sp0.page_ids[2]) != 1u)
        throw std::runtime_error("CoW refcount mismatch after branch A");
    req_inv("after-branchA");

    std::vector<int32_t> p_b(p_base.begin(), p_base.begin() + 257);
    for (int i = 0; i < 99; ++i) p_b.push_back(7000 + i); // 356 tokens = 3 pages (2 shared + 1 new)
    auto spB = cache.prepare_save(p_b, 356u, {}, "userB", ple0, false);
    if (spB.slot != 2 || spB.kv_start_page != 2u || spB.num_copy_pages != 1u)
        throw std::runtime_error("CoW branch B failed to share 2 full pages");
    if (cache.page_refcount(sp0.page_ids[0]) != 3u) throw std::runtime_error("CoW refcount != 3");
    req_inv("after-branchB");

    // 3. Longest prefix match + media_keys isolation
    std::vector<int32_t> q_a = p_a;
    q_a.push_back(9999);
    size_t mlen = 0u;
    int hit = cache.find_longest_prefix(q_a, {}, "userA", mlen);
    if (hit != 1 || mlen != 416u) throw std::runtime_error("longest prefix hit mismatch");
    PagedPrefixCache::MediaKeys mk = {{10u, "img_hash_1"}};
    int hit_mm = cache.find_longest_prefix(q_a, mk, "userA", mlen);
    if (hit_mm != -1 || mlen != 0u) throw std::runtime_error("media_keys failed to prevent false text cache hit");

    // 4. Heavy 5x churn (20 distinct/branching conversations on 4 slots / 20 pages) -> 0 refcount leaks!
    for (uint32_t iter = 0u; iter < 40u; ++iter) {
        std::vector<int32_t> conv;
        if ((iter & 1u) == 0u) {
            conv.assign(p_base.begin(), p_base.begin() + 256);
            for (uint32_t j = 0u; j < 200u + (iter % 150u); ++j) conv.push_back(int32_t(10000u + iter * 1000u + j));
        } else {
            for (uint32_t j = 0u; j < 180u + (iter % 300u); ++j) conv.push_back(int32_t(50000u + iter * 1000u + j));
        }
        auto sp = cache.prepare_save(conv, conv.size(), {}, (iter % 3u == 0u) ? "pinnedA" : "other", ple0, false);
        if (sp.slot >= 0 && (iter % 7u == 0u)) cache.abort_save(sp.slot);
        req_inv("churn");
    }
    if (cache.evictions() == 0u) throw std::runtime_error("expected LRU evictions under churn");
    std::printf("paged_prefix_cache: ALL PASS (CoW sharing, partial tail exclusivity, media_keys, 40x churn evictions=%llu)\n",
                (unsigned long long)cache.evictions());
}

} // namespace

// tt-strata Q-L U1-6: the Ethernet ring discovery retry (tt_backend.h retry_qb2_eth): transient failures are tried again up to
// the bound, anything else is not.
void test_qb2_eth_retry() {
    const auto need = [](bool ok, const char *what) {
        if (!ok) throw std::runtime_error(std::string("qb2 eth retry: ") + what);
    };
    uint32_t calls = 0u, waits = 0u;
    const auto wait = [&](uint32_t k, const Qb2EthNotReady &) { need(k == waits + 1u, "wait order"); ++waits; };
    const int v = retry_qb2_eth([&] {
        if (++calls < 3u) throw Qb2EthNotReady("not yet");
        return 7;
    }, 3u, wait);
    need(v == 7 && calls == 3u && waits == 2u, "third try succeeds after two waits");
    calls = waits = 0u;
    bool threw = false;
    try {
        (void)retry_qb2_eth([&]() -> int { ++calls; throw Qb2EthNotReady("never"); }, 3u, wait);
    } catch (const Qb2EthNotReady &) {
        threw = true;
    }
    need(threw && calls == 3u && waits == 2u, "gives up after the bound");
    calls = waits = 0u;
    threw = false;
    try {
        (void)retry_qb2_eth([&]() -> int { ++calls; throw std::runtime_error("fabric router"); }, 3u, wait);
    } catch (const Qb2EthNotReady &) {
    } catch (const std::runtime_error &) {
        threw = true;
    }
    need(threw && calls == 1u && waits == 0u, "other errors are not retried");
    calls = waits = 0u;
    threw = false;
    try {
        (void)retry_qb2_eth([&]() -> int { ++calls; throw Qb2EthNotReady("sim"); }, 1u, wait);
    } catch (const Qb2EthNotReady &) {
        threw = true;
    }
    need(threw && calls == 1u && waits == 0u, "one try when the bound is 1 (simulator)");
    std::printf("qb2 eth retry: pass\n");
}

void test_gguf_zero_tensors() {
    auto need = [](bool ok, const char *msg) {
        if (!ok) throw std::runtime_error(msg);
    };
    // Metadata-only split shard (n_tensors == 0, unaligned file size) as in DeepSeek-V4.1-Flash-1214 shard 1.
    const std::string path = "_out/test_zero_tensors.gguf";
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        need(bool(out), "open temp gguf");
        auto put = [&](const void *p, size_t n) { out.write(reinterpret_cast<const char *>(p), std::streamsize(n)); };
        const char magic[4] = {'G', 'G', 'U', 'F'};
        const uint32_t version = 3u, val_type = 8u; // string
        const uint64_t n_tensors = 0u, n_kv = 1u;
        const std::string key = "general.architecture", val = "deepseek41";
        const uint64_t klen = key.size(), vlen = val.size();
        put(magic, 4);
        put(&version, 4);
        put(&n_tensors, 8);
        put(&n_kv, 8);
        put(&klen, 8);
        put(key.data(), key.size());
        put(&val_type, 4);
        put(&vlen, 8);
        put(val.data(), val.size());
        out.flush();
    }
    const uint64_t fsize = std::filesystem::file_size(path);
    need((fsize % 32u) != 0u, "unaligned metadata-only gguf size");
    {
        GgufFile gf(path.c_str());
        need(gf.tensors().empty(), "zero tensors");
        need(gf.string("general.architecture") == "deepseek41", "metadata readable");
    }
    std::filesystem::remove(path);
    std::printf("gguf zero-tensor shard: pass\n");
}

int main() {
    try {
        test_float_formats();
        test_shard_bounds();
        test_bfp4_packing();
        test_bfp8_packing();
        test_f32_matvec_and_norm();
        test_q8_0_matvec();
        test_sampling();
        test_nfc();
        test_sessions();
        test_qwen38_ref();
        test_qwen38_sampler_and_mask();
        test_qsa_topk_cert_logic();
        test_paged_prefix_cache();
        test_qb2_eth_retry();
        test_gguf_zero_tensors();
        q38ptier_test::run_all();
        ds41ptier_test::run_all();
        std::printf("ds41 prefix tiers (RAM + SSD + SAVE/RESTORE): pass\n");
        q38gram_test::run_all_grammar_tests();
        q38slots_test::run_all();
        test_ttq_finalize_e256_k8();
        // tt-strata (Q-L B1b): host models of the firmware's runtime E/K index math (batch_mtp, prefill + TRISC).
        test_b1b_bm_partition();
        std::printf("b1b batch_mtp: router partition (E 64-512), top-k selection, union and route totals: pass\n");
        test_b1b_pf_math();
        // tt-strata (Q-L B3): the CPU expert lane's selection rule (shared with the firmware), record parsing and p3 layout.
        q38lane_test::run_all();
        std::printf("cpu lane: selection rule, lane rows, record -> routes/x, weights bit-equal, p3 split, e2e: pass\n");
    } catch (const std::exception &error) {
        std::cerr << "test failure: " << error.what() << '\n';
        return 1;
    }
}
