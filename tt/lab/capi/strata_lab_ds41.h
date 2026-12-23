// tt-strata Q-D D4a-2: the C API's DeepSeek-V4.1-Flash side (one user). strata_lab_open picks it when the model directory holds
// ds41-bfp4e-bfp8d.ttq (docs/tt/deepseek-lab.md D4a-0). It serves strata_lab_prefill / strata_lab_decode / strata_lab_reset with
// the same contract as the Qwen engine (one-user mode); the several-user, prefix and session calls answer STRATA_LAB_ESTATE.
// Included by strata_lab.cpp only (one translation unit; the image is embedded here).
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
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
        const uint32_t users_in = has(offsetof(strata_lab_opts, users), sizeof(uint32_t)) ? o->users : 0u;
        const uint32_t users = users_in == 0u ? 1u : users_in;
        if (users > TT_DS41_MAX_USERS) return "DeepSeek serves 1..4 users (users must be in [0, 4])";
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
        so.users = users;
        so.cold_arena = prefill_min_ != STRATA_LAB_PREFILL_NEVER;
        so.adapt_every = (o->adapt_every == STRATA_LAB_ADAPT_OFF) ? 0u : o->adapt_every;
        so.adapt_swaps = o->adapt_swaps ? o->adapt_swaps : 1u;
        if (has(offsetof(strata_lab_opts, dspark_block), sizeof(uint32_t)) && o->dspark_path != nullptr && *o->dspark_path != '\0') {
            if (users > 1u) return "DeepSeek multi-user (users > 1) does not combine with DSpark";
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
        users_ = users;
        mslots_.clear();
        mslots_.resize(users_);
        for (auto &ms : mslots_) ms.sampler = std::make_unique<Sampler>(TT_DS41_VOCAB);
        mlogits_.assign(TT_DS41_VOCAB, 0u);
        info = strata_lab_info{};
        info.context = o->context;
        info.vocab = TT_DS41_VOCAB;
        info.mtp_k = srv_.engine().has_dspark() ? srv_.engine().dspark_block() : 0u;
        info.users = users_;
        info.dram_mib_per_chip = srv_.engine().dram_used_mb();
        info.load_s = std::chrono::duration<double>(Clock::now() - t0).count();
        std::snprintf(info.decode_image, sizeof(info.decode_image), "%s", "ds41_bm");
        const uintmax_t bytes = std::filesystem::file_size(std::filesystem::path(model_dir) / kWeightsFile, ec);
        std::snprintf(info.weights, sizeof(info.weights), "%s %ju", kWeightsFile, ec ? uintmax_t(0) : bytes);
        std::snprintf(info.model, sizeof(info.model), "%s", "deepseek-v4.1-flash");
        info.n_eos = 1u;
        info.eos_ids[0] = int32_t(srv_.engine().eos());
        info.max_users = users_;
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

    // ---- D4b: several users (1..4), C API version 2 (strata_lab_submit / strata_lab_cancel / strata_lab_step) ----

    std::string submit(const strata_lab_request *rq) {
        SamplingParams sp{};
        if (const std::string why = check(rq->ids, rq->n_ids, rq->max_new, &rq->sampler, sp); !why.empty()) return why;
        if (rq->n_stop > 0u && rq->stop_ids == nullptr) return "stop_ids is NULL";
        MPending p{};
        p.rid = rq->rid;
        p.max_new = rq->max_new;
        p.sp = sp;
        p.ids.assign(rq->ids, rq->ids + rq->n_ids);
        if (rq->n_stop > 0u) p.stops.assign(rq->stop_ids, rq->stop_ids + rq->n_stop);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (live_.count(p.rid) != 0u) return "rid " + std::to_string(p.rid) + " is in use";
            live_.insert(p.rid);
            mpending_.push_back(std::move(p));
        }
        cv_.notify_all();
        return {};
    }

    void cancel(uint64_t rid) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (live_.count(rid) != 0u) cancels_.insert(rid);
        }
        cv_.notify_all();
    }

    void step(strata_lab_event_fn on_event, void *user, uint32_t wait_ms, uint32_t *active_out, uint32_t *queued_out) {
        auto emit = [&](const strata_lab_event &ev) {
            if (on_event != nullptr) on_event(user, &ev);
        };
        auto ms_since = [](Clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        };
        auto active_count = [&]() {
            uint32_t n = 0u;
            for (uint32_t u = 0u; u < users_; ++u) n += mslots_[u].used ? 1u : 0u;
            return n;
        };
        auto is_cancelled = [&](uint64_t rid) {
            std::lock_guard<std::mutex> lk(mu_);
            return cancels_.count(rid) != 0u;
        };
        auto finish_slot = [&](uint32_t u, uint32_t finish, int32_t stop_tok) {
            MSlot &s = mslots_[u];
            s.res.finish = finish;
            s.res.stop_token = stop_tok;
            if (s.first) s.res.decode_ms = ms_since(s.t_first);
            else s.res.prompt_ms = ms_since(s.t_admit);
            strata_lab_event ev{};
            ev.kind = STRATA_LAB_EV_DONE;
            ev.slot = u;
            ev.rid = s.rid;
            ev.token = -1;
            ev.result = s.res;
            const uint64_t rid = s.rid;
            s.used = false;
            s.hist.clear();
            s.stops.clear();
            {
                std::lock_guard<std::mutex> lk(mu_);
                live_.erase(rid);
                cancels_.erase(rid);
            }
            emit(ev);
        };
        auto drain_cancels = [&]() {
            std::vector<MPending> dropped;
            std::vector<uint32_t> cancel_slots;
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (auto it = cancels_.begin(); it != cancels_.end();) {
                    const uint64_t rid = *it;
                    auto pit = std::find_if(mpending_.begin(), mpending_.end(), [&](const MPending &p) { return p.rid == rid; });
                    if (pit != mpending_.end()) {
                        dropped.push_back(std::move(*pit));
                        mpending_.erase(pit);
                        live_.erase(rid);
                        it = cancels_.erase(it);
                        continue;
                    }
                    bool found = false;
                    for (uint32_t u = 0u; u < users_; ++u) {
                        if (mslots_[u].used && mslots_[u].rid == rid) {
                            cancel_slots.push_back(u);
                            found = true;
                            break;
                        }
                    }
                    if (found) ++it;
                    else it = cancels_.erase(it);
                }
            }
            for (const MPending &p : dropped) {
                strata_lab_event ev{};
                ev.kind = STRATA_LAB_EV_DONE;
                ev.slot = UINT32_MAX;
                ev.rid = p.rid;
                ev.token = -1;
                ev.result.finish = STRATA_LAB_FINISH_CANCEL;
                ev.result.stop_token = -1;
                emit(ev);
            }
            for (uint32_t u : cancel_slots) finish_slot(u, STRATA_LAB_FINISH_CANCEL, -1);
        };

        // 0. idle wait
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (active_count() == 0u && mpending_.empty() && cancels_.empty() && wait_ms > 0u) {
                cv_.wait_for(lk, std::chrono::milliseconds(wait_ms), [&] { return !mpending_.empty() || !cancels_.empty(); });
            }
        }
        // 1. cancels
        drain_cancels();

        // 2. admissions into free slots (oldest first; coalesce brief burst when idle so concurrent arrivals batch immediately)
        const uint32_t n_free = users_ - active_count();
        bool have_pending = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            have_pending = !mpending_.empty();
        }
        if (n_free > 0u && have_pending) {
            if (users_ > 1u && active_count() == 0u) {
                const auto hard_end = Clock::now() + std::chrono::milliseconds(15);
                auto quiet_end = Clock::now() + std::chrono::milliseconds(4);
                std::unique_lock<std::mutex> lk(mu_);
                size_t seen = mpending_.size();
                while (mpending_.size() < n_free) {
                    const auto until = std::min(hard_end, quiet_end);
                    if (Clock::now() >= until) break;
                    cv_.wait_until(lk, until, [&] { return mpending_.size() != seen; });
                    if (mpending_.size() != seen) {
                        seen = mpending_.size();
                        quiet_end = Clock::now() + std::chrono::milliseconds(4);
                    }
                }
            }
            std::vector<MPending> take;
            {
                std::lock_guard<std::mutex> lk(mu_);
                while (!mpending_.empty() && take.size() < n_free) {
                    take.push_back(std::move(mpending_.front()));
                    mpending_.pop_front();
                }
            }
            ds41host::Engine &eng = srv_.engine();
            for (MPending &p : take) {
                uint32_t u = 0u;
                while (u < users_ && mslots_[u].used) ++u;
                if (u >= users_) throw std::logic_error("ds41: no free slot for admission");
                MSlot &s = mslots_[u];
                s.used = true;
                s.rid = p.rid;
                s.max_new = p.max_new;
                s.n_prompt = uint32_t(p.ids.size());
                s.last_progress = 0u;
                s.pos = s.n_prompt - 1u;
                s.first = false;
                s.stops = std::move(p.stops);
                s.hist = std::move(p.ids);
                s.res = strata_lab_result{};
                s.res.stop_token = -1;
                s.t_admit = Clock::now();
                s.sampler->begin(p.sp, std::span<const int32_t>(s.hist.data(), s.hist.size()),
                                 uint64_t(s.t_admit.time_since_epoch().count()) ^ s.rid);
                {
                    strata_lab_event ev{};
                    ev.kind = STRATA_LAB_EV_ADMIT;
                    ev.slot = u;
                    ev.rid = s.rid;
                    ev.token = -1;
                    ev.result.stop_token = -1;
                    emit(ev);
                }
                const uint32_t before = s.n_prompt - 1u;
                uint32_t pos = 0u;
                bool cancelled = is_cancelled(s.rid);
                auto emit_prog = [&](uint32_t done) {
                    const uint32_t d = std::min(done, s.n_prompt);
                    if (d != s.last_progress) {
                        s.last_progress = d;
                        strata_lab_event ev{};
                        ev.kind = STRATA_LAB_EV_PROGRESS;
                        ev.slot = u;
                        ev.rid = s.rid;
                        ev.token = -1;
                        ev.done = d;
                        ev.total = s.n_prompt;
                        emit(ev);
                    }
                };
                if (!cancelled && before > 0u && before >= prefill_min_) {
                    for (uint32_t p0 = 0u; p0 < before; p0 += ds41host::Engine::kPfChunk) {
                        if (cancelled || is_cancelled(s.rid)) {
                            cancelled = true;
                            break;
                        }
                        const uint32_t m = std::min(ds41host::Engine::kPfChunk, before - p0);
                        eng.prefill_chunk(s.hist, p0, m, -1, nullptr, [&]() { cancelled = cancelled || is_cancelled(s.rid); }, u);
                        emit_prog(p0 + m);
                    }
                    pos = before;
                }
                while (!cancelled && pos < before) {
                    if (is_cancelled(s.rid)) {
                        cancelled = true;
                        break;
                    }
                    const uint32_t m = std::min<uint32_t>(TT_DS41_MAX_VER, before - pos);
                    if (m > 1u) {
                        eng.verify_window(s.hist, pos, m, nullptr, nullptr, /*backup=*/false, /*capture_taps=*/false,
                                          /*save_logits=*/false, /*bf16_logits=*/false, /*ms=*/nullptr, /*head=*/false, u);
                    } else {
                        (void)eng.step(s.hist, pos, false, nullptr, nullptr, false, false, u);
                    }
                    const uint32_t prev = pos;
                    pos += m;
                    if ((pos >> 6) > (prev >> 6)) emit_prog(pos);
                }
                if (cancelled) finish_slot(u, STRATA_LAB_FINISH_CANCEL, -1);
            }
        }
        // 3. cancels arrived during admission
        drain_cancels();

        // 4. one batched decode step across all active slots
        uint32_t act_u[TT_DS41_MAX_USERS] = {};
        uint32_t act_pos[TT_DS41_MAX_USERS] = {};
        const std::vector<int32_t> *act_hist[TT_DS41_MAX_USERS] = {};
        uint32_t B = 0u;
        bool any_logits = false;
        for (uint32_t u = 0u; u < users_; ++u) {
            if (!mslots_[u].used) continue;
            act_u[B] = u;
            act_pos[B] = mslots_[u].pos;
            act_hist[B] = &mslots_[u].hist;
            any_logits = any_logits || mslots_[u].sampler->needs_logits();
            ++B;
        }
        if (B > 0u) {
            ds41host::Engine &eng = srv_.engine();
            int32_t picked[TT_DS41_MAX_USERS] = {};
            if (B == 1u) {
                const uint32_t u = act_u[0];
                const int32_t greedy = int32_t(eng.step(*act_hist[0], act_pos[0], true, nullptr, nullptr, any_logits, false, u));
                if (any_logits) {
                    eng.read_logits_bf16(mlogits_);
                    picked[0] = mslots_[u].sampler->pick(mlogits_.data(), greedy);
                } else {
                    picked[0] = mslots_[u].sampler->pick(nullptr, greedy);
                }
            } else {
                uint32_t greedy[TT_DS41_MAX_USERS] = {};
                eng.step_batch(act_hist, act_u, act_pos, B, greedy, nullptr, any_logits);
                for (uint32_t i = 0u; i < B; ++i) {
                    const uint32_t u = act_u[i];
                    if (mslots_[u].sampler->needs_logits()) {
                        eng.read_verify_logits(i, /*bf16_logits=*/false, mlogits_);
                        picked[i] = mslots_[u].sampler->pick(mlogits_.data(), int32_t(greedy[i]));
                    } else {
                        picked[i] = mslots_[u].sampler->pick(nullptr, int32_t(greedy[i]));
                    }
                }
            }
            for (uint32_t i = 0u; i < B; ++i) {
                const uint32_t u = act_u[i];
                MSlot &s = mslots_[u];
                if (!s.first) {
                    s.first = true;
                    s.t_first = Clock::now();
                    s.res.prompt_ms = ms_since(s.t_admit);
                    if (s.last_progress < s.n_prompt) {
                        s.last_progress = s.n_prompt;
                        strata_lab_event pev{};
                        pev.kind = STRATA_LAB_EV_PROGRESS;
                        pev.slot = u;
                        pev.rid = s.rid;
                        pev.token = -1;
                        pev.done = s.n_prompt;
                        pev.total = s.n_prompt;
                        emit(pev);
                    }
                }
                const int32_t tok = picked[i];
                bool stop = false;
                for (int32_t st : s.stops) stop = stop || (st == tok);
                if (stop) {
                    finish_slot(u, STRATA_LAB_FINISH_STOP, tok);
                    continue;
                }
                strata_lab_event tev{};
                tev.kind = STRATA_LAB_EV_TOKEN;
                tev.slot = u;
                tev.rid = s.rid;
                tev.token = tok;
                emit(tev);
                ++s.res.generated;
                ++s.pos;
                s.hist.push_back(tok);
                if (s.res.generated >= s.max_new || s.pos >= context_) {
                    finish_slot(u, STRATA_LAB_FINISH_LENGTH, -1);
                }
            }
        }
        if (active_out != nullptr) *active_out = active_count();
        if (queued_out != nullptr) {
            std::lock_guard<std::mutex> lk(mu_);
            *queued_out = uint32_t(mpending_.size());
        }
    }

  private:
    struct MPending {
        uint64_t rid = 0u;
        uint32_t max_new = 0u;
        std::vector<int32_t> ids;
        std::vector<int32_t> stops;
        SamplingParams sp{};
    };
    struct MSlot {
        bool used = false;
        uint64_t rid = 0u;
        uint32_t max_new = 0u, n_prompt = 0u, last_progress = 0u, pos = 0u;
        bool first = false;
        std::vector<int32_t> hist, stops;
        std::unique_ptr<Sampler> sampler;
        strata_lab_result res{};
        Clock::time_point t_admit{}, t_first{};
    };

    ds41host::Serve srv_;
    strata_lab_result res_{};
    uint32_t prefill_min_ = kDefaultPrefillMin, context_ = 0u, max_new_ = 0u, users_ = 1u;
    int32_t pending_ = -1;
    bool active_ = false, prefilled_ = false;
    std::vector<MSlot> mslots_;
    std::vector<uint16_t> mlogits_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<MPending> mpending_;
    std::unordered_set<uint64_t> live_, cancels_;
};

} // namespace strata_lab_ds41
