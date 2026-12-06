// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// Generation settings of one request. A zero temperature is greedy; zero top_k keeps every token. Penalties follow
// vLLM: repetition_penalty divides positive and multiplies negative logits of tokens in the prompt or the output, then
// frequency_penalty and presence_penalty subtract per output occurrence and once per output token. With `logprobs`,
// each pick also gives the log-softmax of the model's logits for the picked token and its `top_logprobs` likeliest.
struct SamplingParams {
    double temperature = 0.0;
    double top_p = 1.0;
    size_t top_k = 0;
    double min_p = 0.0;
    double presence_penalty = 0.0;
    double frequency_penalty = 0.0;
    double repetition_penalty = 1.0;
    bool seeded = false;
    uint64_t seed = 0;
    bool logprobs = false;
    size_t top_logprobs = 0;
};

constexpr size_t sampling_top_logprobs = 20; // The most top_logprobs a request gets.

// Whether picks with `params` read their logits.
bool sampling_needs_logits(const SamplingParams &params);
// Whether picks with `params` need only the sampling_top_logprobs likeliest logits and the vocabulary's log-sum-exp.
bool sampling_top_suffices(const SamplingParams &params);

struct TokenLogprob {
    int32_t token = 0;
    float logprob = 0.0f;
};

struct TokenLogit {
    int32_t token = 0;
    float logit = 0.0f;
};

// A row's likeliest logits, most likely first with ties by lower id, the log of the sum of e^logit over the whole
// vocabulary, and the logit of a target token when one was asked for.
struct TopLogits {
    std::array<TokenLogit, sampling_top_logprobs> top{};
    size_t count = 0;
    double normalizer = 0.0;
    float target = NAN;
};

// Picks the generated tokens of one request at a time from BF16 logits over `vocabulary` tokens: the device's greedy
// token as is when nothing changes it, else greedy or sampled after penalties, temperature, top-k, top-p and min-p.
// Sampling ignores tokens whose probability is below exp(-30) of the likeliest, whose total is below float precision.
class Sampler {
  public:
    explicit Sampler(size_t vocabulary);

    // Starts a request with `prompt`; an unseeded request draws from `entropy`.
    void begin(const SamplingParams &params, std::span<const int32_t> prompt, uint64_t entropy);
    // Whether picks read their logits; without, `pick` takes null logits and returns the greedy token.
    bool needs_logits() const {
        return sampling_needs_logits(params_);
    }
    // The next token from `logits`, whose greedy token is `greedy`.
    int32_t pick(const uint16_t *logits, int32_t greedy);
    // The next token from a row's likeliest logits, which lead with `greedy`; needs sampling_top_suffices. Draws as
    // `pick` does from the full logits.
    int32_t pick_top(const TopLogits &logits, int32_t greedy);
    // The last pick's log-softmax and the likeliest tokens, most likely first, ties by lower id; with `logprobs`.
    float logprob() const {
        return logprob_;
    }
    std::span<const TokenLogprob> top() const {
        return {top_.data(), top_count_};
    }

  private:
    void apply_penalties();
    void find_logprobs(const uint16_t *logits, int32_t token);
    int32_t sample();
    int32_t sample_ranked(float best, float scale, double total_weight);
    int32_t sample_top(const TopLogits &logits);
    void count(int32_t token);
    void rank(const float *keys, float floor);
    float block_floor(size_t count);
    int32_t first_maximum();
    double uniform();

    SamplingParams params_;
    std::vector<float> values_;
    std::vector<float> weights_;      // e^((value - max) / temperature), then scratch for logprobs
    std::vector<double> block_sums_;  // Of the weights
    std::vector<float> block_maxima_; // Of the values, or of the raw logits for logprobs
    std::vector<float> ranked_blocks_;
    std::vector<uint32_t> counts_;   // Output occurrences of each token
    std::vector<uint8_t> in_prompt_; // Prompt tokens, for repetition_penalty
    std::vector<int32_t> touched_;   // Tokens with a count or a prompt mark
    struct Candidate {
        float key; // A value, or a raw logit for logprobs
        int32_t token;
    };
    std::vector<Candidate> candidates_;
    std::array<uint64_t, 4> rng_{};
    float sampled_best_ = 0.0f; // The last sample's largest value and its total weight
    double sampled_total_ = 0.0;
    float logprob_ = 0.0f;
    std::array<TokenLogprob, sampling_top_logprobs> top_{};
    size_t top_count_ = 0;
};
