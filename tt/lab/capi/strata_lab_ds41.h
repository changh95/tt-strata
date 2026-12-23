// tt-strata Q-D D4a-2: the C API's DeepSeek-V4.1-Flash side (one user). strata_lab_open picks it when the model directory holds
// ds41-bfp4e-bfp8d.ttq (docs/tt/deepseek-lab.md D4a-0). It serves strata_lab_prefill / strata_lab_decode / strata_lab_reset with
// the same contract as the Qwen engine (one-user mode); the several-user, prefix and session calls answer STRATA_LAB_ESTATE.
// Included by strata_lab.cpp only (one translation unit; the image is embedded here).
#pragma once

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "ds41_serve.h"
#include "strata_lab.h"

namespace strata_lab_ds41 {

const uint8_t kDs41Brisc[] = {
#include "brisc_ds41_bm.inc"
};

constexpr const char *kWeightsFile = "ds41-bfp4e-bfp8d.ttq";
constexpr uint32_t kDefaultPrefillMin = 224u;                       // measured break-even T=6 verify vs prefill_chunk (queue377)
constexpr uint32_t kMinContext = 4096u, kMaxContext = 1048576u;     // Phase 2B: full native 1M context

inline bool present(const char *model_dir) {
    std::error_code ec;
    return model_dir != nullptr && std::filesystem::is_regular_file(std::filesystem::path(model_dir) / kWeightsFile, ec);
}

using Clock = std::chrono::steady_clock;

class Api {
  public:
    // Checks the options and opens the chips (weights, CPU lane, the cold-expert arena unless the prefill is off). Returns "" or why
    // the options are refused (STRATA_LAB_EINVAL); device failures throw.
    std::string open(const char *model_dir, const strata_lab_opts *o, strata_lab_info &info) {
        auto has = [&](size_t off, size_t sz) { return o->struct_size >= off + sz; };
        if (!has(offsetof(strata_lab_opts, prefill_min), sizeof(uint32_t)) || o->pack_dir == nullptr || *o->pack_dir == '\0')
            return "DeepSeek needs opts.pack_dir (API version 4)";
        if (o->context < kMinContext || o->context > kMaxContext) return "DeepSeek context must be in [4096, 1048576]";
        if (o->mtp_k != 0u || o->router_fmt != 0u || o->shexp_fmt != 0u || o->decode_precision != 0u)
            return "DeepSeek has no MTP or format options: mtp_k, router_fmt, shexp_fmt and decode_precision must be 0";
        if (o->expert_budget_pct != 0u || o->expert_spares != 0u ||
            (o->expert_profile_path != nullptr && *o->expert_profile_path != '\0'))
            return "DeepSeek's expert budget is fixed: expert_budget_pct, expert_spares and expert_profile_path must be 0";
        if (o->users > 1u) return "DeepSeek serves one user (users 0 or 1)";
        if (o->prefix_slots != 0 || o->prefix_ram_mib != 0u || o->prefix_ssd_mib != 0u || o->prefill_segment != 0u)
            return "DeepSeek has no prefix cache or prompt segments: those options must be 0";
        if (o->adapt_every != 0u && o->adapt_every != STRATA_LAB_ADAPT_OFF && o->adapt_every > 1024u)
            return "adapt_every must be in [0, 1024] or STRATA_LAB_ADAPT_OFF";
        if (o->adapt_swaps > 512u) return "adapt_swaps must be in [0, 512]";
        std::error_code ec;
        if (!std::filesystem::is_directory(o->pack_dir, ec)) return std::string("pack_dir ") + o->pack_dir + " is not a directory";
        prefill_min_ = o->prefill_min == 0u ? kDefaultPrefillMin : o->prefill_min;
        ds41host::Options so;
        so.weights_dir = model_dir;
        so.pack_dir = o->pack_dir;
        so.max_ctx = o->context;
        so.cold_arena = prefill_min_ != STRATA_LAB_PREFILL_NEVER;
        so.adapt_every = (o->adapt_every == STRATA_LAB_ADAPT_OFF) ? 0u : o->adapt_every;
        so.adapt_swaps = o->adapt_swaps ? o->adapt_swaps : 1u;
        if (has(offsetof(strata_lab_opts, dspark_block), sizeof(uint32_t)) && o->dspark_path != nullptr && *o->dspark_path != '\0') {
            if (!std::filesystem::is_regular_file(o->dspark_path, ec))
                return std::string("dspark_path ") + o->dspark_path + " is not a regular file";
            if (!std::isfinite(o->dspark_conf) || o->dspark_conf > 1.0f) return "dspark_conf must be finite and <= 1.0";
            if (!std::isfinite(o->dspark_cum) || o->dspark_cum > 1.0f) return "dspark_cum must be finite and <= 1.0";
            if (o->dspark_block > TT_DS41_DSPARK_MAX_T) return "dspark_block must be in [0, 5]";
            so.dspark_path = o->dspark_path;
            so.dspark_conf = o->dspark_conf > 0.0f ? o->dspark_conf : 0.5f;
            so.dspark_cum = o->dspark_cum > 0.0f ? o->dspark_cum : 0.0f;
            so.dspark_block = o->dspark_block ? o->dspark_block : TT_DS41_DSPARK_MAX_T;
        }
        const auto t0 = Clock::now();
        srv_.open(TtFirmwareBackend::silicon, kDs41Brisc, sizeof(kDs41Brisc), so, prefill_min_);
        context_ = o->context;
        info = strata_lab_info{};
        info.context = o->context;
        info.vocab = TT_DS41_VOCAB;
        info.mtp_k = srv_.engine().has_dspark() ? srv_.engine().dspark_block() : 0u;
        info.users = 1u;
        info.dram_mib_per_chip = srv_.engine().dram_used_mb();
        info.load_s = std::chrono::duration<double>(Clock::now() - t0).count();
        std::snprintf(info.decode_image, sizeof(info.decode_image), "%s", "ds41_bm");
        const uintmax_t bytes = std::filesystem::file_size(std::filesystem::path(model_dir) / kWeightsFile, ec);
        std::snprintf(info.weights, sizeof(info.weights), "%s %ju", kWeightsFile, ec ? uintmax_t(0) : bytes);
        std::snprintf(info.model, sizeof(info.model), "%s", "deepseek-v4.1-flash");
        info.n_eos = 1u;
        info.eos_ids[0] = int32_t(srv_.engine().eos());
        info.max_users = 1u;
        info.prefill_min = prefill_min_;
        info.ttq_ahead_s = -1.0;
        return {};
    }

    void reset() {
        active_ = false;
        prefilled_ = false;
    }

    // The request's checks (STRATA_LAB_EINVAL reasons).
    std::string check(const int32_t *ids, uint32_t n_ids, uint32_t max_new, const strata_lab_sampler *s, SamplingParams &sp) const {
        if (ids == nullptr || n_ids == 0u) return "the prompt is empty";
        if (max_new == 0u) return "max_new must be at least 1";
        if (uint64_t(n_ids) + uint64_t(max_new) > uint64_t(context_))
            return "prompt (" + std::to_string(n_ids) + ") + max_new (" + std::to_string(max_new) + ") exceeds the context (" +
                   std::to_string(context_) + ")";
        for (uint32_t i = 0u; i < n_ids; ++i) {
            if (ids[i] < 0 || uint32_t(ids[i]) >= TT_DS41_VOCAB)
                return "token id " + std::to_string(ids[i]) + " at " + std::to_string(i) + " is outside the vocabulary";
        }
        sp = SamplingParams{};
        if (s != nullptr && !std::isfinite(s->temperature)) return "sampler temperature is not finite";
        if (s != nullptr && s->temperature > 0.0f) {
            if (!std::isfinite(1.0f / s->temperature) || !(s->top_p > 0.0f && s->top_p <= 1.0f) || !(s->min_p >= 0.0f && s->min_p <= 1.0f) ||
                !(s->repetition_penalty > 0.0f && std::isfinite(s->repetition_penalty) && std::isfinite(1.0f / s->repetition_penalty)) ||
                !std::isfinite(s->presence_penalty) || !std::isfinite(s->frequency_penalty))
                return "sampler values out of range";
            sp.temperature = s->temperature;
            sp.top_k = s->top_k <= 0 ? 0u : size_t(s->top_k);
            sp.top_p = s->top_p;
            sp.min_p = s->min_p;
            sp.repetition_penalty = s->repetition_penalty;
            sp.presence_penalty = s->presence_penalty;
            sp.frequency_penalty = s->frequency_penalty;
            sp.seeded = true;
            sp.seed = s->seed;
        }
        return {};
    }

    // strata_lab_prefill's DeepSeek side (the arguments already checked). Device failures throw.
    void prefill(const int32_t *ids, uint32_t n_ids, uint32_t max_new, const SamplingParams &sp, strata_lab_progress_fn on_progress,
                 strata_lab_stop_fn should_stop, void *user, strata_lab_result &out) {
        reset();
        res_ = strata_lab_result{};
        res_.stop_token = -1;
        max_new_ = max_new;
        const auto t0 = Clock::now();
        active_ = true;
        const bool done = srv_.prefill(
            ids, n_ids, sp, uint64_t(t0.time_since_epoch().count()),
            [&](uint32_t d) { if (on_progress != nullptr) on_progress(user, d < n_ids ? d : n_ids, n_ids); },
            [&]() { return should_stop != nullptr && should_stop(user) != 0; });
        res_.prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (!done) {
            res_.finish = STRATA_LAB_FINISH_CANCEL;
            reset();
        } else {
            prefilled_ = true;
            pending_ = srv_.first();
        }
        out = res_;
    }

    bool ready_to_decode() const {
        return active_ && prefilled_;
    }

    // strata_lab_decode's DeepSeek side: hands on the first token, then one step a token.
    void decode(const int32_t *stop_ids, uint32_t n_stop, strata_lab_token_fn on_token, strata_lab_stop_fn should_stop, uint32_t poll_ms,
                void *user, strata_lab_result &out) {
        const auto t0 = Clock::now();
        auto last_poll = t0;
        res_.finish = STRATA_LAB_FINISH_LENGTH;
        int32_t tok = pending_;
        for (;;) {
            bool stop = false;
            for (uint32_t i = 0u; i < n_stop; ++i) stop = stop || stop_ids[i] == tok;
            if (stop) {
                res_.finish = STRATA_LAB_FINISH_STOP;
                res_.stop_token = tok;
                break;
            }
            if (on_token != nullptr) on_token(user, tok);
            ++res_.generated;
            if (res_.generated >= max_new_ || srv_.next_pos() >= context_) break;
            const auto now = Clock::now();
            if (should_stop != nullptr && (poll_ms == 0u || std::chrono::duration<double, std::milli>(now - last_poll).count() >= poll_ms)) {
                last_poll = now;
                if (should_stop(user) != 0) {
                    res_.finish = STRATA_LAB_FINISH_CANCEL;
                    break;
                }
            }
            const uint32_t room = std::min(max_new_ - res_.generated, context_ - srv_.next_pos());
            tok = srv_.next(tok, room);
        }
        res_.drafts_offered = srv_.drafts_offered();
        res_.drafts_accepted = srv_.drafts_accepted();
        res_.decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        out = res_;
        reset();
    }

  private:
    ds41host::Serve srv_;
    strata_lab_result res_{};
    uint32_t prefill_min_ = kDefaultPrefillMin, context_ = 0u, max_new_ = 0u;
    int32_t pending_ = -1;
    bool active_ = false, prefilled_ = false;
};

} // namespace strata_lab_ds41
