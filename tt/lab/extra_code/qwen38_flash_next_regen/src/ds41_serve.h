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
        dspark_conf_ = o.dspark_conf;
        dspark_cum_ = o.dspark_cum;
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
    uint32_t drafts_offered() const {
        return drafts_offered_;
    }
    uint32_t drafts_accepted() const {
        return drafts_accepted_;
    }

    // Reads the prompt ids[start_pos..n) (after an optional restored even prefix [0..start_pos)) and computes first().
    // progress(done) after every prefill chunk and every 64 decode positions; stop() is polled at the same points.
    bool prefill(const int32_t *ids, uint32_t n, const SamplingParams &sp, uint64_t entropy, const std::function<void(uint32_t)> &progress,
                 const std::function<bool()> &stop, uint32_t start_pos = 0u,
                 const std::function<void(uint32_t)> &on_before_last = {}) {
        if (n == 0u || n > max_ctx_ || start_pos >= n || (start_pos & 1u) != 0u) {
            throw std::runtime_error("ds41 serve: invalid prompt/start_pos (" + std::to_string(start_pos) + " / " + std::to_string(n) +
                                     ", context " + std::to_string(max_ctx_) + ")");
        }
        spec_q_.clear();
        spec_i_ = 0u;
        drafts_offered_ = 0u;
        drafts_accepted_ = 0u;
        hist_.assign(ids, ids + n);
        sampler_->begin(sp, std::span<const int32_t>(ids, n), entropy);
        const uint32_t before = n - 1u;                                 // positions before the last
        uint32_t p = start_pos;
        prefill_s_ = 0.0;
        if (p > 0u) progress(p);
        const uint32_t suffix_before = (before > p) ? (before - p) : 0u;
        if (suffix_before > 0u && suffix_before >= prefill_min_) {
            bool cancel = false;                                        // asked while a chunk ran: honoured after it
            for (uint32_t p0 = p; p0 < before; p0 += Engine::kPfChunk) {
                if (cancel || stop()) {
                    return false;
                }
                const uint32_t m = std::min(Engine::kPfChunk, before - p0);
                prefill_s_ += eng_.prefill_chunk(hist_, p0, m, -1, nullptr, [&]() { cancel = cancel || stop(); });
                progress(p0 + m);
            }
            p = before;
        }
        while (p < before) {
            if (stop()) {
                return false;
            }
            const uint32_t m = std::min<uint32_t>(TT_DS41_MAX_VER, before - p);
            const bool want_tap = eng_.has_dspark() && (p + m + TT_DS41_WINDOW > n);
            if (m > 1u) {
                eng_.verify_window(hist_, p, m, nullptr, nullptr, /*backup=*/false, /*capture_taps=*/want_tap,
                                   /*save_logits=*/false, /*bf16_logits=*/false, /*ms=*/nullptr, /*head=*/false);
                if (want_tap) eng_.dspark_seed_from_verify(p, m);
            } else {
                (void)eng_.step(hist_, p, false, nullptr, nullptr, false, want_tap);
                if (want_tap) eng_.dspark_seed_from_step(p);
            }
            const uint32_t prev = p;
            p += m;
            if ((p >> 6) > (prev >> 6)) {
                progress(p);
            }
        }
        if (on_before_last) on_before_last(before);
        first_ = pick(before);
        next_pos_ = n;
        committed_len_ = n;
        progress(n);
        return true;
    }

    // Advances committed KV by one headless token so an odd-length turn ends cleanly on an even boundary for prefix snapshotting.
    void commit_tail(int32_t tok) {
        if (committed_len_ >= max_ctx_ || committed_len_ != hist_.size()) return;
        const uint32_t p = committed_len_;
        hist_.push_back(tok);
        const bool tap = eng_.has_dspark();
        (void)eng_.step(hist_, p, /*head=*/false, nullptr, nullptr, /*save_logits=*/false, tap);
        if (tap) eng_.dspark_seed_from_step(p);
        committed_len_ = p + 1u;
        next_pos_ = committed_len_;
    }

    int32_t first() const {
        return first_;
    }
    double prefill_seconds() const {
        return prefill_s_;
    }
    const std::vector<int32_t> &hist() const {
        return hist_;
    }
    uint32_t committed_len() const {
        return committed_len_;
    }

    // Feeds tok (the last token handed on) at the next position and returns the token after it. When DSpark is loaded and the
    // request is greedy, runs confidence-gated speculative verification up to `room` remaining tokens (stopping before any
    // stop_id so device KV never overshoots an early STOP) and serves accepted tokens from spec_q_.
    int32_t next(int32_t tok, uint32_t room = 1u, const int32_t *stop_ids = nullptr, uint32_t n_stop = 0u) {
        if (spec_i_ < spec_q_.size()) {
            const int32_t t = spec_q_[spec_i_++];
            ++next_pos_;
            return t;
        }
        const uint32_t p0 = next_pos_;
        const uint32_t ctx_room = (max_ctx_ > p0) ? (max_ctx_ - p0) : 0u;
        const uint32_t eff_room = std::min(room, ctx_room);
        if (eng_.has_dspark() && !sampler_->needs_logits() && eff_room > 1u) {
            const uint32_t T_d = eng_.dspark_block();
            const uint32_t max_ver_d = std::min<uint32_t>(TT_DS41_MAX_VER - 1u, eff_room - 1u);
            uint32_t dtok[TT_DS41_MAX_VER] = {};
            float dconf[TT_DS41_MAX_VER] = {};
            uint32_t keep_d = 0u;
            const bool use_suffix = (std::getenv("TT_DS41_SUFFIX") == nullptr) || (std::atoi(std::getenv("TT_DS41_SUFFIX")) != 0);
            if (use_suffix && max_ver_d >= 4u) {
                const uint32_t ns = ds41_suffix_draft(hist_, tok, nullptr, 0u, dtok, max_ver_d, 6u);
                if (ns >= 4u) keep_d = ns;
            }
            if (keep_d == 0u) {
                eng_.dspark_draft(p0, uint32_t(tok), T_d, dtok, dconf);
                float cum = 1.0f;
                const uint32_t max_d = std::min<uint32_t>(T_d, max_ver_d);
                while (keep_d < max_d && dconf[keep_d] >= dspark_conf_ && (cum *= dconf[keep_d]) >= dspark_cum_) {
                    ++keep_d;
                }
                if (use_suffix && keep_d >= 4u && keep_d < max_ver_d) {
                    keep_d += ds41_suffix_draft(hist_, tok, dtok, keep_d, dtok + keep_d, max_ver_d - keep_d, 6u);
                }
            }
            if (keep_d > 0u) {
                const uint32_t T_v = keep_d + 1u;
                hist_.push_back(tok);
                for (uint32_t d = 0u; d < keep_d; ++d) hist_.push_back(int32_t(dtok[d]));
                uint32_t vtok[TT_DS41_MAX_VER] = {};
                eng_.verify_window(hist_, p0, T_v, vtok, nullptr, true, true);
                auto is_stop = [&](uint32_t tid) {
                    for (uint32_t i = 0u; i < n_stop; ++i) if (stop_ids[i] == int32_t(tid)) return true;
                    return false;
                };
                uint32_t m = 0u;
                while (m < keep_d && vtok[m] == dtok[m] && !is_stop(vtok[m])) ++m;
                const uint32_t keep_v = m + 1u;
                if (keep_v < T_v) eng_.rollback_window(keep_v);
                eng_.dspark_seed_from_verify(p0, keep_v);
                hist_.resize(p0 + keep_v);
                committed_len_ = p0 + keep_v;
                drafts_offered_ += keep_d;
                drafts_accepted_ += m;
                spec_q_.resize(keep_v);
                for (uint32_t j = 0u; j < keep_v; ++j) spec_q_[j] = int32_t(vtok[j]);
                spec_i_ = 1u;
                ++next_pos_;
                return spec_q_[0];
            }
        }
        hist_.push_back(tok);
        const int32_t t = pick(p0);
        committed_len_ = p0 + 1u;
        ++next_pos_;
        return t;
    }
    uint32_t next_pos() const {
        return next_pos_;
    }

  private:
    int32_t pick(uint32_t pos) {
        const bool need = sampler_->needs_logits();
        const bool tap = eng_.has_dspark();
        const int32_t greedy = int32_t(eng_.step(hist_, pos, true, nullptr, nullptr, need, tap));
        if (tap) eng_.dspark_seed_from_step(pos);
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
    std::vector<int32_t> spec_q_;
    size_t spec_i_ = 0u;
    uint32_t prefill_min_ = 0u, max_ctx_ = 0u, next_pos_ = 0u, committed_len_ = 0u;
    uint32_t drafts_offered_ = 0u, drafts_accepted_ = 0u;
    float dspark_conf_ = 0.5f, dspark_cum_ = 0.0f;
    int32_t first_ = -1;
    double prefill_s_ = 0.0;
};

} // namespace ds41host
