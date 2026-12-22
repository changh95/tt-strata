// tt-strata Q-D D4a-2: one DeepSeek-V4.1-Flash sequence for serving (the C API's DeepSeek side, tt/lab/capi/strata_lab_ds41.cpp).
// The prompt's positions 0 .. N-2 go through the prefill (FORWARD_PF chunks of ds41host::Engine::kPfChunk) when there are at
// least prefill_min of them, else through decode without the head (the short-prompt path, docs/tt/deepseek-lab.md D4a-0); position
// N-1 runs through decode with the head and gives the first generated token. Then one token a step. A pick is the device's argmax
// when the request is greedy without penalties; otherwise every chip's head logits are read back (32,320 F32 a chip) and tt-lab's
// Sampler (sampling.h: penalties, temperature, top-k / top-p / min-p, seed) picks from them as BF16.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "ds41_engine.h"
#include "sampling.h"

namespace ds41host {

class Serve {
  public:
    void open(TtFirmwareBackend backend, const uint8_t *program, size_t program_size, const Options &o, uint32_t prefill_min) {
        eng_.open(backend, program, program_size, o);
        prefill_min_ = prefill_min;
        max_ctx_ = o.max_ctx;
        sampler_ = std::make_unique<Sampler>(TT_DS41_VOCAB);
        logits_.assign(TT_DS41_VOCAB, 0u);
    }

    Engine &engine() {
        return eng_;
    }
    uint32_t max_ctx() const {
        return max_ctx_;
    }
    uint32_t prefill_min() const {
        return prefill_min_;
    }

    // Reads the prompt ids[0..n) and computes the first generated token (first()). progress(done) after every prefill chunk and
    // every 64 decode positions; stop() is polled at the same points and between them; returns false when it asked to end.
    bool prefill(const int32_t *ids, uint32_t n, const SamplingParams &sp, uint64_t entropy, const std::function<void(uint32_t)> &progress,
                 const std::function<bool()> &stop) {
        if (n == 0u || n > max_ctx_) {
            throw std::runtime_error("ds41 serve: a prompt of " + std::to_string(n) + " tokens (context " + std::to_string(max_ctx_) + ")");
        }
        hist_.assign(ids, ids + n);
        sampler_->begin(sp, std::span<const int32_t>(ids, n), entropy);
        const uint32_t before = n - 1u;                                 // positions before the last
        uint32_t p = 0u;
        prefill_s_ = 0.0;
        if (before > 0u && before >= prefill_min_) {
            bool cancel = false;                                        // asked while a chunk ran: honoured after it
            for (uint32_t p0 = 0u; p0 < before; p0 += Engine::kPfChunk) {
                if (cancel || stop()) {
                    return false;
                }
                const uint32_t m = std::min(Engine::kPfChunk, before - p0);
                prefill_s_ += eng_.prefill_chunk(hist_, p0, m, -1, nullptr, [&]() { cancel = cancel || stop(); });
                progress(p0 + m);
            }
            p = before;
        }
        for (; p < before; ++p) {
            if ((p & 15u) == 0u && stop()) {
                return false;
            }
            (void)eng_.step(hist_, p, false);
            if ((p & 63u) == 63u) {
                progress(p + 1u);
            }
        }
        first_ = pick(before);
        next_pos_ = n;
        progress(n);
        return true;
    }

    int32_t first() const {
        return first_;
    }
    double prefill_seconds() const {
        return prefill_s_;
    }

    // Feeds tok (the last token handed on) at the next position and returns the token after it. The caller keeps the context
    // bound (next_pos() < max_ctx()).
    int32_t next(int32_t tok) {
        hist_.push_back(tok);
        const int32_t t = pick(next_pos_);
        ++next_pos_;
        return t;
    }
    uint32_t next_pos() const {
        return next_pos_;
    }

  private:
    int32_t pick(uint32_t pos) {
        const bool need = sampler_->needs_logits();
        const int32_t greedy = int32_t(eng_.step(hist_, pos, true, nullptr, nullptr, need));
        if (!need) {
            return sampler_->pick(nullptr, greedy);
        }
        eng_.read_logits_bf16(logits_);
        return sampler_->pick(logits_.data(), greedy);
    }

    Engine eng_;
    std::unique_ptr<Sampler> sampler_;
    std::vector<uint16_t> logits_;                                       // BF16, the whole vocabulary
    std::vector<int32_t> hist_;
    uint32_t prefill_min_ = 0u, max_ctx_ = 0u, next_pos_ = 0u;
    int32_t first_ = -1;
    double prefill_s_ = 0.0;
};

} // namespace ds41host
