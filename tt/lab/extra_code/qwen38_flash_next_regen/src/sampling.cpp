// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "sampling.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>

namespace {

// Tokens per block, whose maxima and weight sums let sampling and logprobs skip most of the vocabulary.
constexpr size_t block = 256;
// Top-p alone first ranks the tokens within rank_floor of the likeliest's logit after temperature, then rank_step more
// at a time.
constexpr float rank_floor = -8.0f;
constexpr float rank_step = 8.0f;

// Eight lanes in GCC vector extensions, which compile to AVX2 on x86-64-v3 without intrinsics.
using f32x8 = float __attribute__((vector_size(32)));
using i32x8 = int32_t __attribute__((vector_size(32)));
using u32x8 = uint32_t __attribute__((vector_size(32)));
using u16x8 = uint16_t __attribute__((vector_size(16)));

template<typename To, typename From> To load(const From *from) {
    To to;
    std::memcpy(&to, from, sizeof(to));
    return to;
}

template<typename From, typename To> void store(To *to, From from) {
    std::memcpy(to, &from, sizeof(from));
}

float lane_max(f32x8 lanes) {
    float best = lanes[0];
    for (int i = 1; i < 8; ++i) {
        best = std::max(best, lanes[i]);
    }
    return best;
}

// e^x for x <= 0 to about float precision and at least e^-87.
f32x8 exp_nonpositive(f32x8 x) {
    const f32x8 low = f32x8{} - 87.0f;
    x = x > low ? x : low;
    // Rounds to the nearest integer while |x| < 2^22.
    const f32x8 n = (x * 1.44269504f + 12582912.0f) - 12582912.0f;
    const f32x8 f = x - n * 0.693145752f - n * 1.42860677e-6f;
    const f32x8 p =
        1.0f + f * (1.0f + f * (0.5f + f * (1.0f / 6.0f + f * (1.0f / 24.0f + f * (1.0f / 120.0f + f / 720.0f)))));
    return p * std::bit_cast<f32x8>((__builtin_convertvector(n, i32x8) + 127) << 23);
}

// Widens `count` BF16 values, a multiple of 8, to floats.
void widen_bf16(const uint16_t *bits, float *out, size_t count) {
    for (size_t i = 0; i < count; i += 8) {
        store(out + i, __builtin_convertvector(load<u16x8>(bits + i), u32x8) << 16);
    }
}

// The maximum of each block of `values` into `maxima`, and their maximum.
float block_maxima(const float *values, size_t count, float *maxima) {
    float best = -INFINITY;
    for (size_t b = 0; b * block < count; ++b) {
        f32x8 lanes = f32x8{} - INFINITY;
        for (size_t i = b * block; i < std::min(count, (b + 1) * block); i += 8) {
            const f32x8 v = load<f32x8>(values + i);
            lanes = v > lanes ? v : lanes;
        }
        maxima[b] = lane_max(lanes);
        best = std::max(best, maxima[b]);
    }
    return best;
}

// e^((values - shift) * scale) into `weights` and each block's sum into `sums`; returns their total.
double exp_blocks(const float *values, size_t count, float shift, float scale, float *weights, double *sums) {
    double total = 0.0;
    for (size_t b = 0; b * block < count; ++b) {
        f32x8 lanes{};
        for (size_t i = b * block; i < std::min(count, (b + 1) * block); i += 8) {
            const f32x8 w = exp_nonpositive((load<f32x8>(values + i) - shift) * scale);
            store(weights + i, w);
            lanes += w;
        }
        sums[b] = 0.0;
        for (int i = 0; i < 8; ++i) {
            sums[b] += double(lanes[i]);
        }
        total += sums[b];
    }
    return total;
}

uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

uint64_t rotl(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

} // namespace

Sampler::Sampler(size_t vocabulary)
    : values_(vocabulary), weights_(vocabulary), block_sums_((vocabulary + block - 1) / block),
      block_maxima_(block_sums_.size()), counts_(vocabulary, 0), in_prompt_(vocabulary, 0) {
    if (vocabulary == 0 || vocabulary % 8) {
        throw std::runtime_error("sampling needs a vocabulary of a nonzero multiple of 8 tokens");
    }
    touched_.reserve(vocabulary);
    candidates_.reserve(vocabulary);
    ranked_blocks_.reserve(block_sums_.size());
}

void Sampler::begin(const SamplingParams &params, std::span<const int32_t> prompt, uint64_t entropy) {
    if (params.top_logprobs > sampling_top_logprobs) {
        throw std::runtime_error("top_logprobs above " + std::to_string(sampling_top_logprobs));
    }
    for (const int32_t token : touched_) {
        counts_[size_t(token)] = 0;
        in_prompt_[size_t(token)] = 0;
    }
    touched_.clear();
    params_ = params;
    if (params.repetition_penalty != 1.0) {
        for (const int32_t token : prompt) {
            if (token < 0 || size_t(token) >= values_.size()) {
                throw std::runtime_error("prompt token " + std::to_string(token) + " is outside the vocabulary");
            }
            if (!in_prompt_[size_t(token)]) {
                in_prompt_[size_t(token)] = 1;
                touched_.push_back(token);
            }
        }
    }
    uint64_t state = params.seeded ? params.seed : entropy;
    for (uint64_t &word : rng_) {
        word = splitmix64(state);
    }
}

namespace {

bool penalized(const SamplingParams &params) {
    return params.presence_penalty != 0.0 || params.frequency_penalty != 0.0 || params.repetition_penalty != 1.0;
}

bool changes_logits(const SamplingParams &params) {
    return params.temperature > 0.0 || penalized(params);
}

} // namespace

bool sampling_needs_logits(const SamplingParams &params) {
    return params.logprobs || changes_logits(params);
}

bool sampling_top_suffices(const SamplingParams &params) {
    return !penalized(params) && (params.temperature == 0.0 || (params.top_k && params.top_k <= sampling_top_logprobs));
}

// xoshiro256**, as a double in [0, 1).
double Sampler::uniform() {
    const uint64_t result = rotl(rng_[1] * 5, 7) * 9;
    const uint64_t t = rng_[1] << 17;
    rng_[2] ^= rng_[0];
    rng_[3] ^= rng_[1];
    rng_[1] ^= rng_[2];
    rng_[0] ^= rng_[3];
    rng_[2] ^= t;
    rng_[3] = rotl(rng_[3], 45);
    return double(result >> 11) * 0x1.0p-53;
}

void Sampler::apply_penalties() {
    const float repetition = float(params_.repetition_penalty);
    for (const int32_t token : touched_) {
        const uint32_t count = counts_[size_t(token)];
        float value = values_[size_t(token)];
        if (repetition != 1.0f) {
            value = value > 0.0f ? value / repetition : value * repetition;
        }
        value -=
            float(params_.frequency_penalty) * float(count) + float(params_.presence_penalty) * (count ? 1.0f : 0.0f);
        values_[size_t(token)] = value;
    }
}

// Samples from values_ after temperature, then min-p, top-k and top-p in vLLM's order.
int32_t Sampler::sample() {
    const size_t count = values_.size();
    const float best = block_maxima(values_.data(), count, block_maxima_.data());
    const float scale = float(1.0 / params_.temperature);
    const double total = exp_blocks(values_.data(), count, best, scale, weights_.data(), block_sums_.data());
    sampled_best_ = best;
    sampled_total_ = total;
    if (params_.min_p > 0.0 || params_.top_k || params_.top_p < 1.0) {
        return sample_ranked(best, scale, total);
    }
    double target = uniform() * total;
    size_t b = 0;
    for (; b + 1 < block_sums_.size() && target >= block_sums_[b]; ++b) {
        target -= block_sums_[b];
    }
    const size_t last = std::min(count, (b + 1) * block) - 1;
    for (size_t i = b * block; i < last; ++i) {
        target -= double(weights_[i]);
        if (target < 0.0) {
            return int32_t(i);
        }
    }
    return int32_t(last);
}

// Ranks the tokens whose `keys` reach `floor`, from the blocks whose maximum does, largest first, ties by lower id.
void Sampler::rank(const float *keys, float floor) {
    candidates_.clear();
    for (size_t b = 0; b < block_maxima_.size(); ++b) {
        if (block_maxima_[b] < floor) {
            continue;
        }
        for (size_t i = b * block; i < std::min(values_.size(), (b + 1) * block); ++i) {
            if (keys[i] >= floor) {
                candidates_.push_back({keys[i], int32_t(i)});
            }
        }
    }
    std::sort(candidates_.begin(), candidates_.end(), [](const Candidate &a, const Candidate &b) {
        return a.key > b.key || (a.key == b.key && a.token < b.token);
    });
}

// The `count`th largest block maximum, below which the blocks of the largest hold at least `count` keys; -infinity
// when there are fewer blocks.
float Sampler::block_floor(size_t count) {
    if (count == 0 || count > block_maxima_.size()) {
        return -INFINITY;
    }
    ranked_blocks_.assign(block_maxima_.begin(), block_maxima_.end());
    std::nth_element(ranked_blocks_.begin(), ranked_blocks_.begin() + ptrdiff_t(count - 1), ranked_blocks_.end(),
                     std::greater<float>());
    return ranked_blocks_[count - 1];
}

// Samples from weights_, which total `total_weight`, over the likeliest tokens that min-p, top-k and top-p keep. Ranks
// only the values from a floor that holds every token min-p and top-k keep or, for top-p alone, that falls until the
// ranked tokens hold its mass.
int32_t Sampler::sample_ranked(float best, float scale, double total_weight) {
    const bool bounded = params_.min_p > 0.0 || params_.top_k;
    const float min_floor = params_.min_p > 0.0 ? best + float(std::log(params_.min_p)) / scale : -INFINITY;
    float floor = std::max(min_floor, params_.top_k ? block_floor(params_.top_k) : best + rank_floor / scale);
    for (;; floor -= rank_step / scale) {
        // Weights stop at e^-87, so a floor this low ranks every finite value.
        const bool everything = floor <= best - 88.0f / scale;
        rank(values_.data(), floor);
        const size_t kept = params_.top_k ? std::min(candidates_.size(), params_.top_k) : candidates_.size();
        double total = total_weight;
        if (bounded) {
            total = 0.0;
            for (size_t i = 0; i < kept; ++i) {
                total += double(weights_[size_t(candidates_[i].token)]);
            }
        }
        size_t nucleus = kept;
        if (params_.top_p < 1.0) {
            double mass = 0.0;
            for (nucleus = 0; nucleus < kept && mass < params_.top_p * total; ++nucleus) {
                mass += double(weights_[size_t(candidates_[nucleus].token)]);
            }
            if (mass < params_.top_p * total && !bounded && !everything) {
                continue;
            }
            total = mass;
        }
        double target = uniform() * total;
        for (size_t i = 0; i + 1 < nucleus; ++i) {
            target -= double(weights_[size_t(candidates_[i].token)]);
            if (target < 0.0) {
                return candidates_[i].token;
            }
        }
        return candidates_[nucleus - 1].token;
    }
}

// The raw log-softmax of `token`, and the likeliest top_logprobs tokens. Sampling at temperature 1 without penalties
// already ranked and summed the raw logits.
void Sampler::find_logprobs(const uint16_t *logits, int32_t token) {
    const size_t count = values_.size();
    const bool sampled_raw = params_.temperature == 1.0 && !penalized(params_);
    if (!sampled_raw) {
        widen_bf16(logits, weights_.data(), count);
    }
    const float *raw = sampled_raw ? values_.data() : weights_.data();
    const float best = sampled_raw ? sampled_best_ : block_maxima(raw, count, block_maxima_.data());
    if (!std::isfinite(best)) {
        throw std::runtime_error("logits hold a nonfinite maximum");
    }
    const float value = raw[size_t(token)];
    top_count_ = std::min(params_.top_logprobs, count);
    if (top_count_) {
        rank(raw, block_floor(top_count_));
    }
    const double total =
        sampled_raw ? sampled_total_ : exp_blocks(raw, count, best, 1.0f, weights_.data(), block_sums_.data());
    const double normalizer = double(best) + std::log(total);
    logprob_ = float(double(value) - normalizer);
    for (size_t i = 0; i < top_count_; ++i) {
        top_[i] = {candidates_[i].token, float(double(candidates_[i].key) - normalizer)};
    }
}

int32_t Sampler::pick(const uint16_t *logits, int32_t greedy) {
    int32_t token = greedy;
    if (changes_logits(params_)) {
        widen_bf16(logits, values_.data(), values_.size());
        apply_penalties();
        token = params_.temperature > 0.0 ? sample() : first_maximum();
    }
    if (params_.logprobs) {
        find_logprobs(logits, token);
    }
    count(token);
    return token;
}

void Sampler::count(int32_t token) {
    if (counts_[size_t(token)]++ == 0 && !in_prompt_[size_t(token)]) {
        touched_.push_back(token);
    }
}

int32_t Sampler::pick_top(const TopLogits &logits, int32_t greedy) {
    if (!sampling_top_suffices(params_)) {
        throw std::runtime_error("these sampling parameters need the full logits");
    }
    if (logits.count < std::min(params_.top_k, sampling_top_logprobs) || logits.count == 0 ||
        logits.top[0].token != greedy) {
        throw std::runtime_error("the likeliest logits do not lead with the greedy token");
    }
    const int32_t token = params_.temperature > 0.0 ? sample_top(logits) : greedy;
    if (params_.logprobs) {
        const auto picked = std::find_if(logits.top.begin(), logits.top.begin() + ptrdiff_t(logits.count),
                                         [&](const TokenLogit &entry) { return entry.token == token; });
        logprob_ = float(double(picked->logit) - logits.normalizer);
        top_count_ = std::min(params_.top_logprobs, logits.count);
        for (size_t i = 0; i < top_count_; ++i) {
            top_[i] = {logits.top[i].token, float(double(logits.top[i].logit) - logits.normalizer)};
        }
    }
    count(token);
    return token;
}

// sample_ranked over the likeliest logits, which hold every token top_k keeps.
int32_t Sampler::sample_top(const TopLogits &logits) {
    constexpr size_t lanes = (sampling_top_logprobs + 7) / 8 * 8;
    const float best = logits.top[0].logit;
    const float scale = float(1.0 / params_.temperature);
    float values[lanes], weights[lanes];
    for (size_t i = 0; i < lanes; ++i) {
        values[i] = i < logits.count ? logits.top[i].logit : best;
    }
    for (size_t i = 0; i < lanes; i += 8) {
        store(weights + i, exp_nonpositive((load<f32x8>(values + i) - best) * scale));
    }
    const float min_floor = params_.min_p > 0.0 ? best + float(std::log(params_.min_p)) / scale : -INFINITY;
    size_t kept = 0;
    while (kept < std::min(logits.count, params_.top_k) && values[kept] >= min_floor) {
        ++kept;
    }
    double total = 0.0;
    for (size_t i = 0; i < kept; ++i) {
        total += double(weights[i]);
    }
    size_t nucleus = kept;
    if (params_.top_p < 1.0) {
        double mass = 0.0;
        for (nucleus = 0; nucleus < kept && mass < params_.top_p * total; ++nucleus) {
            mass += double(weights[nucleus]);
        }
        total = mass;
    }
    double target = uniform() * total;
    for (size_t i = 0; i + 1 < nucleus; ++i) {
        target -= double(weights[i]);
        if (target < 0.0) {
            return logits.top[i].token;
        }
    }
    return logits.top[nucleus - 1].token;
}

// The lowest token of the largest value.
int32_t Sampler::first_maximum() {
    const float best = block_maxima(values_.data(), values_.size(), block_maxima_.data());
    const size_t b = size_t(std::find(block_maxima_.begin(), block_maxima_.end(), best) - block_maxima_.begin());
    return int32_t(std::find(values_.begin() + ptrdiff_t(b * block), values_.end(), best) - values_.begin());
}
