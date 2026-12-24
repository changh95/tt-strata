// tt-strata Q-D D4a/D4b/D4c/C3: the C API's DeepSeek-V4.1-Flash side (1..4 users, DSpark hybrid, RAM+SSD prefix cache,
// SAVE/RESTORE session files, and C3 interleaved prefill). strata_lab_open picks it when the model directory holds
// ds41-bfp4e-bfp8d.ttq. Included by strata_lab.cpp only (one translation unit; the image is embedded here).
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

#include "ds41_prefix_tier.h"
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

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

class Api {
  public:
    // Checks the options and opens the chips (weights, CPU lane, cold-expert arena unless prefill off, optional DSpark,
    // optional RAM/SSD prefix tiers and C3 interleaved prefill). Returns "" or why the options are refused (EINVAL).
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
        const int32_t prefix_slots = has(offsetof(strata_lab_opts, prefix_slots), sizeof(int32_t)) ? o->prefix_slots : 0;
        if (prefix_slots != 0)
            return "DeepSeek prefix cache lives in host RAM/SSD (0 GDDR6 cost): prefix_slots must be 0; use prefix_ram_mib";
        const uint32_t ram_mib = has(offsetof(strata_lab_opts, prefix_ram_mib), sizeof(uint32_t)) ? o->prefix_ram_mib : 0u;
        const uint32_t spill_min = has(offsetof(strata_lab_opts, prefix_spill_min), sizeof(uint32_t)) ? o->prefix_spill_min : 0u;
        if (ram_mib > (1u << 20)) return "prefix_ram_mib must be at most 1 TiB";
        const uint32_t ssd_mib = has(offsetof(strata_lab_opts, prefix_ssd_mib), sizeof(uint32_t)) ? o->prefix_ssd_mib : 0u;
        const char *ssd_dir = has(offsetof(strata_lab_opts, prefix_ssd_dir), sizeof(const char *)) ? o->prefix_ssd_dir : nullptr;
        if (ssd_mib > 0u && (ram_mib == 0u || ssd_dir == nullptr || *ssd_dir == '\0'))
            return "prefix_ssd_mib needs prefix_ram_mib and prefix_ssd_dir";
        std::error_code ec;
        if (ssd_mib > 0u && !std::filesystem::is_directory(ssd_dir, ec))
            return std::string("prefix_ssd_dir ") + ssd_dir + " is not a directory";
        const uint32_t pf_seg_in = has(offsetof(strata_lab_opts, prefill_segment), sizeof(uint32_t)) ? o->prefill_segment : 0u;
        const uint32_t ilv_in = has(offsetof(strata_lab_opts, interleave_rounds), sizeof(uint32_t)) ? o->interleave_rounds : 0u;
        if (pf_seg_in > 0u && pf_seg_in < ds41host::Engine::kPfChunk)
            return "DeepSeek prefill_segment must be 0 (off) or at least 2048";
        if (o->adapt_every != 0u && o->adapt_every != STRATA_LAB_ADAPT_OFF && o->adapt_every > 1024u)
            return "adapt_every must be in [0, 1024] or STRATA_LAB_ADAPT_OFF";
        if (o->adapt_swaps > 512u) return "adapt_swaps must be in [0, 512]";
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
        dspark_conf_ = so.dspark_conf;
        dspark_cum_ = so.dspark_cum;
        prefill_segment_ = (pf_seg_in / ds41host::Engine::kPfChunk) * ds41host::Engine::kPfChunk;
        interleave_rounds_ = std::clamp<uint32_t>(ilv_in == 0u ? 2u : ilv_in, 1u, 16u);
        const auto t0 = Clock::now();
        srv_.open(TtFirmwareBackend::silicon, kDs41Brisc, sizeof(kDs41Brisc), so, prefill_min_);
        context_ = o->context;
        users_ = users;
        mslots_.clear();
        mslots_.resize(users_);
        for (auto &ms : mslots_) {
            ms.sampler = std::make_unique<Sampler>(TT_DS41_VOCAB);
            if (users_ > 1u && srv_.engine().has_dspark()) {
                ms.tap_ring.assign(size_t(TT_DS41_WINDOW) * 3u * TT_DS41_DIM, 0.0f);
            }
        }
        mlogits_.assign(TT_DS41_VOCAB, 0u);
        // Q-D D4c: configure Host-RAM and optional SSD prefix cache tiers (0 GDDR6 cost)
        if (ram_mib > 0u) {
            ram_.configure(uint64_t(ram_mib) << 20, spill_min == 0u ? ds41ptier::kMinPrefixTokens : spill_min);
            if (ssd_mib > 0u) {
                ssd_.configure(ssd_dir, uint64_t(ssd_mib) << 20, srv_.engine().prefix_fingerprint());
            }
        }
        info = strata_lab_info{};
        info.context = o->context;
        info.vocab = TT_DS41_VOCAB;
        info.mtp_k = srv_.engine().has_dspark() ? srv_.engine().dspark_block() : 0u;
        info.users = users_;
        info.dram_mib_per_chip = srv_.engine().dram_used_mb();
        info.wt_slots_mib = info.dram_mib_per_chip;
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

    bool one_user_busy() const { return active_; }
    uint32_t users() const { return users_; }
    bool prefix_enabled() const { return ram_.enabled(); }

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

    // ---- Q-D D4c: plan, prefix stats, and SAVE / RESTORE session files ----

    uint32_t plan(const int32_t *ids, uint32_t n_ids, const char *cache_key) const {
        if (!ram_.enabled() || ids == nullptr || n_ids < 2u) return 0u;
        const std::string key = (cache_key != nullptr) ? std::string(cache_key) : std::string();
        const uint32_t rl = ram_.plan(ids, n_ids, key);
        const uint32_t sl = ssd_.enabled() ? ssd_.plan(ids, n_ids, key) : 0u;
        return std::max(rl, sl);
    }

    void get_prefix_stats(strata_lab_prefix_stats &out) const {
        out = strata_lab_prefix_stats{};
        out.struct_size = sizeof(strata_lab_prefix_stats);
        const auto rs = ram_.stats();
        out.ram_cap_bytes = rs.cap_bytes;
        out.ram_bytes = rs.bytes;
        out.ram_entries = rs.entries;
        out.spills = rs.spills;
        out.spill_bytes = rs.spill_bytes;
        out.restores = rs.restores;
        out.restore_bytes = rs.restore_bytes;
        out.dropped = rs.dropped;
        out.too_short = rs.too_short;
        out.spill_ms = rs.spill_ms;
        out.restore_ms = rs.restore_ms;
        const auto ss = ssd_.stats();
        out.ssd_cap_bytes = ss.cap_bytes;
        out.ssd_bytes = ss.bytes;
        out.ssd_entries = ss.entries;
        out.ssd_stored = ss.stored;
        out.ssd_loaded = ss.loaded;
        out.ssd_dropped = ss.dropped;
        out.ssd_failed = ss.failed;
        out.ssd_store_ms = ss.store_ms;
        out.ssd_load_ms = ss.load_ms;
    }

    int save_session(const char *path, uint64_t min_free_bytes, uint32_t *tokens_out, uint64_t *bytes_out, double *ms_out,
                     int *published_out, std::string &err) {
        if (published_out != nullptr) *published_out = 0;
        if (!ram_.enabled()) {
            err = "SAVE needs the prefix cache (opts.prefix_ram_mib > 0)";
            return STRATA_LAB_EINVAL;
        }
        const auto t0 = Clock::now();
        ds41ptier::Ds41PrefixEntry ssd_end{}, ssd_prompt{};
        const ds41ptier::Ds41PrefixEntry *end_e = nullptr;
        const ds41ptier::Ds41PrefixEntry *prompt_e = nullptr;
        const uint32_t end_len = uint32_t(last_conv_.size()) & ~1u;
        if (end_len >= ds41ptier::kMinPrefixTokens) {
            end_e = ram_.find_exact(last_conv_, end_len);
            if (end_e == nullptr && ssd_.enabled() && ssd_.find_exact(last_conv_, end_len, ssd_end)) end_e = &ssd_end;
        }
        if (end_e == nullptr) {
            end_e = ram_.newest();
            if (end_e == nullptr && ssd_.enabled() && ssd_.newest(ssd_end)) end_e = &ssd_end;
        }
        if (end_e == nullptr) {
            err = "SAVE: no cached conversation to save";
            return STRATA_LAB_EINVAL;
        }
        const uint32_t prompt_len = uint32_t(last_prompt_len_) & ~1u;
        if (prompt_len >= ds41ptier::kMinPrefixTokens && prompt_len != end_e->n_tokens && prompt_len <= last_conv_.size()) {
            prompt_e = ram_.find_exact(last_conv_, prompt_len);
            if (prompt_e == nullptr && ssd_.enabled() && ssd_.find_exact(last_conv_, prompt_len, ssd_prompt)) prompt_e = &ssd_prompt;
        }
        std::vector<const ds41ptier::Ds41PrefixEntry *> ents;
        ents.push_back(end_e);
        if (prompt_e != nullptr) ents.push_back(prompt_e);
        bool pub = false;
        uint64_t fbytes = 0u;
        const ds41ptier::FileStatus st = ds41ptier::save_session_file(
            path != nullptr ? std::string(path) : std::string(), min_free_bytes, srv_.engine().prefix_fingerprint(), ents, &pub, &err,
            &fbytes);
        if (published_out != nullptr) *published_out = pub ? 1 : 0;
        if (st == ds41ptier::FileStatus::OK) {
            if (tokens_out != nullptr) *tokens_out = end_e->n_tokens;
            if (bytes_out != nullptr) *bytes_out = fbytes;
            if (ms_out != nullptr) *ms_out = ms_since(t0);
            return STRATA_LAB_OK;
        }
        if (st == ds41ptier::FileStatus::ESTORAGE) return STRATA_LAB_ESTORAGE;
        if (st == ds41ptier::FileStatus::ERR_INVAL) return STRATA_LAB_EINVAL;
        return STRATA_LAB_EIO;
    }

    int restore_session(const char *path, uint32_t *tokens_out, uint64_t *bytes_out, double *ms_out, std::string &err) {
        if (!ram_.enabled()) {
            err = "RESTORE needs the prefix cache (opts.prefix_ram_mib > 0)";
            return STRATA_LAB_EINVAL;
        }
        const auto t0 = Clock::now();
        std::vector<ds41ptier::Ds41PrefixEntry> ents;
        uint64_t fbytes = 0u;
        const ds41ptier::FileStatus st = ds41ptier::read_session_file(
            path != nullptr ? std::string(path) : std::string(), srv_.engine().prefix_fingerprint(), srv_.engine().prefix_layout(),
            context_, srv_.engine().has_dspark(), &ents, &err, &fbytes);
        if (st != ds41ptier::FileStatus::OK) {
            return (st == ds41ptier::FileStatus::ERR_INVAL) ? STRATA_LAB_EINVAL : STRATA_LAB_EIO;
        }
        const uint32_t main_tok = ents.front().n_tokens;
        last_conv_ = ents.front().tokens;
        last_prompt_len_ = (ents.size() >= 2u) ? ents[1].n_tokens : main_tok;
        bool kept_main = false;
        // Import secondary prompt checkpoint first, then primary end state last (newest in LRU)
        for (size_t idx = ents.size(); idx-- > 0u;) {
            ds41ptier::Ds41PrefixEntry e = std::move(ents[idx]);
            const bool is_main = (idx == 0u);
            bool spilled_ok = false;
            const bool in_ram = ram_.put(std::move(e), [&](ds41ptier::Ds41PrefixEntry &&ev) {
                if (ssd_.enabled()) spilled_ok = ssd_.store(std::move(ev)) || spilled_ok;
            });
            if (is_main) kept_main = in_ram || spilled_ok;
        }
        if (!kept_main) {
            err = "RESTORE: session entry does not fit in prefix RAM or SSD tier";
            return STRATA_LAB_EINVAL;
        }
        if (tokens_out != nullptr) *tokens_out = main_tok;
        if (bytes_out != nullptr) *bytes_out = fbytes;
        if (ms_out != nullptr) *ms_out = ms_since(t0);
        return STRATA_LAB_OK;
    }

    // ---- One-user API (strata_lab_prefill / strata_lab_decode) ----

    void prefill(const int32_t *ids, uint32_t n_ids, uint32_t max_new, const SamplingParams &sp, strata_lab_progress_fn on_progress,
                 strata_lab_stop_fn should_stop, void *user, strata_lab_result &out) {
        reset();
        res_ = strata_lab_result{};
        res_.stop_token = -1;
        max_new_ = max_new;
        cur_prompt_len_ = n_ids;
        const auto t0 = Clock::now();
        active_ = true;
        const uint32_t reused = restore_prefix_for(0u, ids, n_ids, std::string());
        res_.reused = reused;
        const bool done = srv_.prefill(
            ids, n_ids, sp, uint64_t(t0.time_since_epoch().count()),
            [&](uint32_t d) { if (on_progress != nullptr) on_progress(user, d < n_ids ? d : n_ids, n_ids); },
            [&]() { return should_stop != nullptr && should_stop(user) != 0; }, reused,
            [&](uint32_t before) {
                // Odd n_ids -> before = n_ids - 1 is EVEN; snapshot before step(before) mutates ring_dram/state_dram!
                if ((n_ids & 1u) != 0u && ram_.enabled() && before >= ram_.spill_min() && before > reused) {
                    save_prefix_snapshot(0u, srv_.hist(), before, std::string());
                }
            });
        res_.prompt_ms = ms_since(t0);
        if (!done) {
            res_.finish = STRATA_LAB_FINISH_CANCEL;
            reset();
        } else {
            // Even n_ids -> kv_len == n_ids is EVEN; snapshot cleanly after step(n_ids - 1).
            if ((n_ids & 1u) == 0u && ram_.enabled() && n_ids >= ram_.spill_min() && n_ids > reused) {
                save_prefix_snapshot(0u, srv_.hist(), n_ids, std::string());
            }
            prefilled_ = true;
            pending_ = srv_.first();
        }
        out = res_;
    }

    bool ready_to_decode() const {
        return active_ && prefilled_;
    }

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
            if (should_stop != nullptr && (poll_ms == 0u || ms_since(last_poll) >= double(poll_ms))) {
                last_poll = now;
                if (should_stop(user) != 0) {
                    res_.finish = STRATA_LAB_FINISH_CANCEL;
                    break;
                }
            }
            const uint32_t room = std::min(max_new_ - res_.generated, context_ - srv_.next_pos());
            tok = srv_.next(tok, room, stop_ids, n_stop);
        }
        res_.drafts_offered = srv_.drafts_offered();
        res_.drafts_accepted = srv_.drafts_accepted();
        res_.decode_ms = ms_since(t0);
        if (res_.finish != STRATA_LAB_FINISH_CANCEL) {
            // Advance odd committed_len by 1 headless token (stop_token or last emitted token) so ring/state land cleanly on EVEN boundary
            if (ram_.enabled() && (srv_.committed_len() & 1u) != 0u && srv_.committed_len() < context_ && tok >= 0) {
                srv_.commit_tail(tok);
            }
            const uint32_t c_len = srv_.committed_len();
            if (ram_.enabled() && (c_len & 1u) == 0u && c_len >= ram_.spill_min() && c_len > res_.reused && c_len <= srv_.hist().size()) {
                save_prefix_snapshot(0u, srv_.hist(), c_len, std::string());
            }
            last_conv_.assign(srv_.hist().begin(), srv_.hist().begin() + std::min<size_t>(c_len, srv_.hist().size()));
            last_prompt_len_ = cur_prompt_len_;
        }
        out = res_;
        reset();
    }

    // ---- D4b + Hybrid DSpark + D4c + C3: several users (1..4) ----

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
        if (rq->cache_key != nullptr) p.cache_key = rq->cache_key;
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
        auto active_count = [&]() {
            uint32_t n = 0u;
            for (uint32_t u = 0u; u < users_; ++u) n += mslots_[u].used ? 1u : 0u;
            return n;
        };
        auto is_cancelled = [&](uint64_t rid) {
            std::lock_guard<std::mutex> lk(mu_);
            return cancels_.count(rid) != 0u;
        };
        auto flush_dspark_taps = [&](uint32_t u) {
            MSlot &s = mslots_[u];
            if (!srv_.engine().has_dspark() || s.dspark_dirty == 0u || s.tap_ring.empty()) return;
            const uint32_t n = std::min<uint32_t>(s.dspark_dirty, TT_DS41_WINDOW);
            const uint32_t p_start = s.dspark_last_pos + 1u - n;
            constexpr size_t kTapFloats = 3u * TT_DS41_DIM;
            if (tap_upload_.size() < size_t(n) * kTapFloats) tap_upload_.resize(size_t(n) * kTapFloats);
            for (uint32_t i = 0u; i < n; ++i) {
                const uint32_t rslot = (p_start + i) % TT_DS41_WINDOW;
                std::memcpy(tap_upload_.data() + size_t(i) * kTapFloats, s.tap_ring.data() + size_t(rslot) * kTapFloats,
                            kTapFloats * sizeof(float));
            }
            srv_.engine().dspark_seed_from_host_taps(p_start, n, tap_upload_.data(), nullptr, u);
            s.dspark_dirty = 0u;
        };
        auto finish_slot = [&](uint32_t u, uint32_t finish, int32_t stop_tok, int32_t tail_tok = -1) {
            MSlot &s = mslots_[u];
            if (finish != STRATA_LAB_FINISH_CANCEL && ram_.enabled()) {
                if ((s.kv_len & 1u) != 0u && s.kv_len < context_ && tail_tok >= 0) {
                    flush_dspark_taps(u);
                    s.hist.resize(s.kv_len);
                    s.hist.push_back(tail_tok);
                    const bool use_dspark = srv_.engine().has_dspark();
                    (void)srv_.engine().step(s.hist, s.kv_len, false, nullptr, nullptr, false, use_dspark, u);
                    if (use_dspark) srv_.engine().dspark_seed_from_step(s.kv_len, nullptr, u);
                    ++s.kv_len;
                }
                if ((s.kv_len & 1u) == 0u && s.kv_len >= ram_.spill_min() && s.kv_len > s.res.reused && s.kv_len <= s.hist.size()) {
                    flush_dspark_taps(u);
                    save_prefix_snapshot(u, s.hist, s.kv_len, s.cache_key);
                }
            }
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
            s.dspark_dirty = 0u;
            s.hist.clear();
            s.stops.clear();
            s.cache_key.clear();
            {
                std::lock_guard<std::mutex> lk(mu_);
                live_.erase(rid);
                cancels_.erase(rid);
            }
            emit(ev);
        };
        auto drain_cancels = [&](uint32_t skip_mask) {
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
                            if (((skip_mask >> u) & 1u) == 0u) cancel_slots.push_back(u);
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
        auto run_decode_round = [&](uint32_t skip_mask) -> bool {
            uint32_t act_u[TT_DS41_MAX_USERS] = {};
            uint32_t act_pos[TT_DS41_MAX_USERS] = {};
            const std::vector<int32_t> *act_hist[TT_DS41_MAX_USERS] = {};
            uint32_t B = 0u;
            bool any_logits = false;
            for (uint32_t u = 0u; u < users_; ++u) {
                if (!mslots_[u].used || ((skip_mask >> u) & 1u) != 0u) continue;
                act_u[B] = u;
                act_pos[B] = mslots_[u].pos;
                act_hist[B] = &mslots_[u].hist;
                any_logits = any_logits || mslots_[u].sampler->needs_logits();
                ++B;
            }
            if (B == 0u) return false;
            ds41host::Engine &eng = srv_.engine();
            // Hybrid D4b + DSpark: when exactly 1 greedy user is active (and past its first token), run DSpark verify!
            if (B == 1u) {
                const uint32_t u = act_u[0];
                MSlot &s = mslots_[u];
                const bool use_dspark = eng.has_dspark();
                if (use_dspark) flush_dspark_taps(u);
                const uint32_t rem_gen = (s.max_new > s.res.generated) ? (s.max_new - s.res.generated) : 0u;
                const uint32_t rem_ctx = (context_ > s.pos) ? (context_ - s.pos) : 0u;
                const uint32_t room = std::min(rem_gen, rem_ctx);
                if (use_dspark && s.first && !s.sampler->needs_logits() && room > 1u) {
                    const uint32_t p0 = s.pos;
                    const uint32_t T_d = eng.dspark_block();
                    uint32_t dtok[TT_DS41_DSPARK_MAX_T] = {};
                    float dconf[TT_DS41_DSPARK_MAX_T] = {};
                    eng.dspark_draft(p0, uint32_t(s.hist[p0]), T_d, dtok, dconf, nullptr, u);
                    uint32_t keep_d = 0u;
                    float cum = 1.0f;
                    const uint32_t max_d = std::min<uint32_t>(T_d, room - 1u);
                    while (keep_d < max_d && dconf[keep_d] >= dspark_conf_ && (cum *= dconf[keep_d]) >= dspark_cum_) ++keep_d;
                    if (keep_d > 0u) {
                        const uint32_t T_v = keep_d + 1u;
                        for (uint32_t d = 0u; d < keep_d; ++d) s.hist.push_back(int32_t(dtok[d]));
                        uint32_t vtok[TT_DS41_MAX_VER] = {};
                        eng.verify_window(s.hist, p0, T_v, vtok, nullptr, true, true, false, false, nullptr, true, u);
                        auto is_stop = [&](int32_t tid) {
                            for (int32_t st : s.stops) if (st == tid) return true;
                            return false;
                        };
                        uint32_t m = 0u;
                        while (m < keep_d && vtok[m] == dtok[m] && !is_stop(int32_t(vtok[m]))) ++m;
                        const uint32_t keep_v = m + 1u;
                        if (keep_v < T_v) eng.rollback_window(keep_v);
                        eng.dspark_seed_from_verify(p0, keep_v, nullptr, u);
                        s.hist.resize(p0 + keep_v);
                        s.kv_len = p0 + keep_v;
                        s.res.drafts_offered += keep_d;
                        s.res.drafts_accepted += m;
                        bool ended = false;
                        for (uint32_t j = 0u; j < keep_v; ++j) {
                            const int32_t tok = int32_t(vtok[j]);
                            if (is_stop(tok)) {
                                finish_slot(u, STRATA_LAB_FINISH_STOP, tok, tok);
                                ended = true;
                                break;
                            }
                            strata_lab_event tev{};
                            tev.kind = STRATA_LAB_EV_TOKEN;
                            tev.slot = u;
                            tev.rid = s.rid;
                            tev.token = tok;
                            emit(tev);
                            ++s.res.generated;
                            if (s.res.generated >= s.max_new || (p0 + j + 1u) >= context_) {
                                finish_slot(u, STRATA_LAB_FINISH_LENGTH, -1, tok);
                                ended = true;
                                break;
                            }
                        }
                        if (!ended) {
                            s.pos = p0 + keep_v;
                            s.hist.push_back(int32_t(vtok[m]));
                        }
                        return true;
                    }
                }
                const int32_t greedy = int32_t(eng.step(*act_hist[0], act_pos[0], true, nullptr, nullptr, any_logits, use_dspark, u));
                if (use_dspark) eng.dspark_seed_from_step(act_pos[0], nullptr, u);
                int32_t tok = 0;
                if (any_logits) {
                    eng.read_logits_bf16(mlogits_);
                    tok = s.sampler->pick(mlogits_.data(), greedy);
                } else {
                    tok = s.sampler->pick(nullptr, greedy);
                }
                s.kv_len = act_pos[0] + 1u;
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
                    if ((s.n_prompt & 1u) == 0u && ram_.enabled() && s.n_prompt >= ram_.spill_min() && s.n_prompt > s.res.reused) {
                        save_prefix_snapshot(u, s.hist, s.n_prompt, s.cache_key);
                    }
                }
                bool stop = false;
                for (int32_t st : s.stops) stop = stop || (st == tok);
                if (stop) {
                    finish_slot(u, STRATA_LAB_FINISH_STOP, tok, tok);
                } else {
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
                        finish_slot(u, STRATA_LAB_FINISH_LENGTH, -1, tok);
                    }
                }
                return true;
            }
            // B >= 2: batched multi-user step_batch
            const bool cap_taps = eng.has_dspark();
            uint32_t greedy[TT_DS41_MAX_USERS] = {};
            eng.step_batch(act_hist, act_u, act_pos, B, greedy, nullptr, any_logits, nullptr, cap_taps);
            if (cap_taps) {
                eng.read_verify_taps(B, batch_taps_);
                constexpr size_t kTapFloats = 3u * TT_DS41_DIM;
                for (uint32_t i = 0u; i < B; ++i) {
                    MSlot &s = mslots_[act_u[i]];
                    const uint32_t rslot = act_pos[i] % TT_DS41_WINDOW;
                    std::memcpy(s.tap_ring.data() + size_t(rslot) * kTapFloats, batch_taps_.data() + size_t(i) * kTapFloats,
                                kTapFloats * sizeof(float));
                    s.dspark_last_pos = act_pos[i];
                    if (s.dspark_dirty < TT_DS41_WINDOW) ++s.dspark_dirty;
                }
            }
            int32_t picked[TT_DS41_MAX_USERS] = {};
            for (uint32_t i = 0u; i < B; ++i) {
                const uint32_t u = act_u[i];
                if (mslots_[u].sampler->needs_logits()) {
                    eng.read_verify_logits(i, /*bf16_logits=*/false, mlogits_);
                    picked[i] = mslots_[u].sampler->pick(mlogits_.data(), int32_t(greedy[i]));
                } else {
                    picked[i] = mslots_[u].sampler->pick(nullptr, int32_t(greedy[i]));
                }
            }
            for (uint32_t i = 0u; i < B; ++i) {
                const uint32_t u = act_u[i];
                MSlot &s = mslots_[u];
                s.kv_len = act_pos[i] + 1u;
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
                    if ((s.n_prompt & 1u) == 0u && ram_.enabled() && s.n_prompt >= ram_.spill_min() && s.n_prompt > s.res.reused) {
                        flush_dspark_taps(u);
                        save_prefix_snapshot(u, s.hist, s.n_prompt, s.cache_key);
                    }
                }
                const int32_t tok = picked[i];
                bool stop = false;
                for (int32_t st : s.stops) stop = stop || (st == tok);
                if (stop) {
                    finish_slot(u, STRATA_LAB_FINISH_STOP, tok, tok);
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
                    finish_slot(u, STRATA_LAB_FINISH_LENGTH, -1, tok);
                }
            }
            return true;
        };

        // 0. idle wait
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (active_count() == 0u && mpending_.empty() && cancels_.empty() && wait_ms > 0u) {
                cv_.wait_for(lk, std::chrono::milliseconds(wait_ms), [&] { return !mpending_.empty() || !cancels_.empty(); });
            }
        }
        // 1. cancels
        drain_cancels(0u);

        // 2. admissions into free slots (C3: when prefill_segment > 0 and others are decoding, admit 1 at a time to interleave)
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
            const uint32_t take_max = (prefill_segment_ > 0u && active_count() > 0u) ? 1u : n_free;
            std::vector<MPending> take;
            {
                std::lock_guard<std::mutex> lk(mu_);
                while (!mpending_.empty() && take.size() < take_max) {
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
                s.kv_len = 0u;
                s.dspark_dirty = 0u;
                s.dspark_last_pos = 0u;
                s.first = false;
                s.stops = std::move(p.stops);
                s.hist = std::move(p.ids);
                s.cache_key = std::move(p.cache_key);
                s.res = strata_lab_result{};
                s.res.stop_token = -1;
                s.t_admit = Clock::now();
                s.sampler->begin(p.sp, std::span<const int32_t>(s.hist.data(), s.hist.size()),
                                 uint64_t(s.t_admit.time_since_epoch().count()) ^ s.rid);
                const uint32_t reused = restore_prefix_for(u, s.hist.data(), s.n_prompt, s.cache_key);
                s.res.reused = reused;
                s.kv_len = reused;
                {
                    strata_lab_event ev{};
                    ev.kind = STRATA_LAB_EV_ADMIT;
                    ev.slot = u;
                    ev.rid = s.rid;
                    ev.token = -1;
                    ev.result.stop_token = -1;
                    ev.result.reused = reused;
                    emit(ev);
                }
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
                if (reused > 0u) emit_prog(reused);
                const uint32_t before = s.n_prompt - 1u;
                uint32_t pos = reused;
                const uint32_t suffix_before = (before > pos) ? (before - pos) : 0u;
                bool cancelled = is_cancelled(s.rid);
                if (!cancelled && suffix_before > 0u && suffix_before >= prefill_min_) {
                    uint32_t seg_done = 0u;
                    for (uint32_t p0 = pos; p0 < before; p0 += ds41host::Engine::kPfChunk) {
                        if (cancelled || is_cancelled(s.rid)) {
                            cancelled = true;
                            break;
                        }
                        const uint32_t m = std::min(ds41host::Engine::kPfChunk, before - p0);
                        eng.prefill_chunk(s.hist, p0, m, -1, nullptr, [&]() { cancelled = cancelled || is_cancelled(s.rid); }, u);
                        emit_prog(p0 + m);
                        seg_done += m;
                        // C3 interleaved prefill: let already-decoding users run decode rounds between segments
                        if (prefill_segment_ > 0u && !cancelled && (p0 + m < before) && seg_done >= prefill_segment_) {
                            seg_done = 0u;
                            for (uint32_t r = 0u; r < interleave_rounds_; ++r) {
                                drain_cancels(1u << u);
                                if (!run_decode_round(1u << u)) break;
                            }
                        }
                    }
                    pos = before;
                }
                while (!cancelled && pos < before) {
                    if (is_cancelled(s.rid)) {
                        cancelled = true;
                        break;
                    }
                    const uint32_t m = std::min<uint32_t>(TT_DS41_MAX_VER, before - pos);
                    const bool want_tap = eng.has_dspark() && (pos + m + TT_DS41_WINDOW > s.n_prompt);
                    if (m > 1u) {
                        eng.verify_window(s.hist, pos, m, nullptr, nullptr, /*backup=*/false, /*capture_taps=*/want_tap,
                                          /*save_logits=*/false, /*bf16_logits=*/false, /*ms=*/nullptr, /*head=*/false, u);
                        if (want_tap) eng.dspark_seed_from_verify(pos, m, nullptr, u);
                    } else {
                        (void)eng.step(s.hist, pos, false, nullptr, nullptr, false, want_tap, u);
                        if (want_tap) eng.dspark_seed_from_step(pos, nullptr, u);
                    }
                    const uint32_t prev = pos;
                    pos += m;
                    if ((pos >> 6) > (prev >> 6)) emit_prog(pos);
                }
                if (cancelled) {
                    finish_slot(u, STRATA_LAB_FINISH_CANCEL, -1);
                } else {
                    s.kv_len = before;
                    // Odd n_prompt -> before = n_prompt - 1 is EVEN; snapshot before step(before) mutates ring_dram/state_dram!
                    if ((s.n_prompt & 1u) != 0u && ram_.enabled() && before >= ram_.spill_min() && before > s.res.reused) {
                        save_prefix_snapshot(u, s.hist, before, s.cache_key);
                    }
                }
            }
        }
        // 3. cancels arrived during admission
        drain_cancels(0u);
        // 4. one batched decode round across all active slots
        (void)run_decode_round(0u);

        if (active_out != nullptr) *active_out = active_count();
        if (queued_out != nullptr) {
            std::lock_guard<std::mutex> lk(mu_);
            *queued_out = uint32_t(mpending_.size());
        }
    }

  private:
    void save_prefix_snapshot(uint32_t slot, const std::vector<int32_t> &toks, uint32_t raw_len, const std::string &cache_key) {
        const uint32_t L = raw_len & ~1u;
        if (!ram_.enabled() || L < ram_.spill_min() || L > toks.size()) return;
        ds41ptier::Ds41PrefixEntry e{};
        e.n_tokens = L;
        e.has_dspark = srv_.engine().has_dspark();
        e.tokens.assign(toks.begin(), toks.begin() + L);
        e.cache_key = cache_key;
        e.blob.resize(size_t(srv_.engine().prefix_layout().blob_bytes(L, e.has_dspark)));
        const auto t0 = Clock::now();
        srv_.engine().save_prefix_slot(slot, L, e.has_dspark, e.blob.data());
        ram_.add_spill_ms(ms_since(t0));
        ram_.put(std::move(e), [&](ds41ptier::Ds41PrefixEntry &&evicted) {
            if (ssd_.enabled()) ssd_.store(std::move(evicted));
        });
    }

    uint32_t restore_prefix_for(uint32_t slot, const int32_t *ids, uint32_t n_ids, const std::string &cache_key) {
        if (!ram_.enabled() || ids == nullptr || n_ids < 2u) return 0u;
        const uint32_t rl = ram_.plan(ids, n_ids, cache_key);
        uint64_t ssd_bsz = 0u;
        const uint32_t sl = ssd_.enabled() ? ssd_.plan(ids, n_ids, cache_key, &ssd_bsz) : 0u;
        if (rl == 0u && sl == 0u) return 0u;
        if (rl >= sl) {
            const ds41ptier::Ds41PrefixEntry *ep = ram_.lookup(ids, n_ids, cache_key);
            if (ep == nullptr) return 0u;
            const auto t0 = Clock::now();
            srv_.engine().restore_prefix_slot(slot, ep->n_tokens, ep->has_dspark, ep->blob.data());
            ram_.add_restore_ms(ms_since(t0));
            return ep->n_tokens;
        }
        const bool promote = (ssd_bsz <= ram_.capacity());
        ds41ptier::Ds41PrefixEntry tmp{};
        if (!ssd_.load(ids, n_ids, cache_key, promote, tmp)) return 0u;
        const uint32_t L = tmp.n_tokens;
        const auto t0 = Clock::now();
        srv_.engine().restore_prefix_slot(slot, L, tmp.has_dspark, tmp.blob.data());
        ram_.add_restore_ms(ms_since(t0));
        if (promote) {
            ram_.put(std::move(tmp), [&](ds41ptier::Ds41PrefixEntry &&ev) {
                if (ssd_.enabled()) ssd_.store(std::move(ev));
            });
        }
        return L;
    }

    struct MPending {
        uint64_t rid = 0u;
        uint32_t max_new = 0u;
        std::vector<int32_t> ids;
        std::vector<int32_t> stops;
        SamplingParams sp{};
        std::string cache_key;
    };
    struct MSlot {
        bool used = false;
        uint64_t rid = 0u;
        uint32_t max_new = 0u, n_prompt = 0u, last_progress = 0u, pos = 0u, kv_len = 0u;
        uint32_t dspark_dirty = 0u, dspark_last_pos = 0u;
        bool first = false;
        std::vector<int32_t> hist, stops;
        std::string cache_key;
        std::vector<float> tap_ring;
        std::unique_ptr<Sampler> sampler;
        strata_lab_result res{};
        Clock::time_point t_admit{}, t_first{};
    };

    ds41host::Serve srv_;
    strata_lab_result res_{};
    uint32_t prefill_min_ = kDefaultPrefillMin, context_ = 0u, max_new_ = 0u, users_ = 1u;
    uint32_t prefill_segment_ = 0u, interleave_rounds_ = 2u;
    float dspark_conf_ = 0.5f, dspark_cum_ = 0.0f;
    int32_t pending_ = -1;
    bool active_ = false, prefilled_ = false;
    std::vector<int32_t> last_conv_;
    size_t last_prompt_len_ = 0u, cur_prompt_len_ = 0u;
    ds41ptier::Ds41PrefixRamTier ram_;
    ds41ptier::Ds41PrefixSsdTier ssd_;
    std::vector<MSlot> mslots_;
    std::vector<uint16_t> mlogits_;
    std::vector<float> batch_taps_, tap_upload_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<MPending> mpending_;
    std::unordered_set<uint64_t> live_, cancels_;
};

} // namespace strata_lab_ds41
