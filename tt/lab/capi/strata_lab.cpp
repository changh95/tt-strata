// SPDX-License-Identifier: Apache-2.0
// strata_lab.cpp: the C API of strata_lab.h over tt-lab's UnifiedEngine (src/qwen38_engine.h), one user slot, ids in and out.
// Built by rules.py as _out/libstrata_lab.so with tt-lab's own flags (and -fPIC).
#include "strata_lab.h"
#include "strata_lab_stream.h"

#include "qwen38_engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// tt-lab's serving firmware images, as src/qwen38_serve.cpp embeds them.
const uint8_t kPfBrisc[] = {
#include "brisc_qwen38_prefill.inc"
};
const uint8_t kPfTr0[] = {
#include "trisc0_pf.inc"
};
const uint8_t kPfTr1[] = {
#include "trisc1_pf.inc"
};
const uint8_t kPfTr2[] = {
#include "trisc2_pf.inc"
};
const uint8_t kDecBrisc[] = {
#include "brisc_qwen38_decode.inc"
};
const uint8_t kBmBrisc[] = {
#include "brisc_qwen38_batch_mtp.inc"
};
const uint8_t kSwitchStub[] = {
#include "brisc_switch_stub.inc"
};

q38uni::FirmwareBlobs serve_blobs() {
    return {kPfBrisc, sizeof(kPfBrisc), kPfTr0, sizeof(kPfTr0), kPfTr1, sizeof(kPfTr1), kPfTr2, sizeof(kPfTr2),
            kDecBrisc, sizeof(kDecBrisc), kBmBrisc, sizeof(kBmBrisc), kSwitchStub, sizeof(kSwitchStub)};
}

constexpr const char *kBuild = "tt-lab 719936ff + strata capi v1";
constexpr const char *kWeightsFile = "model-bfp4e-bfp8d-mtp.ttq";

struct PrefillCancelled {};

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int fail(int rc, char *err, size_t err_len, const std::string &msg) {
    if (err != nullptr && err_len > 0u) std::snprintf(err, err_len, "%s", msg.c_str());
    return rc;
}

std::atomic<bool> g_open_busy{false};

} // namespace

struct strata_lab {
    q38srv::UnifiedEngine eng;
    strata_lab_info info{};
    bool fatal = false;       // a device or runtime failure: only close is allowed
    bool active = false;      // a request was admitted and not released
    bool prefilled = false;   // its first generated token exists
    uint32_t max_new = 0u;
    strata_lab_stream::State stream{}; // the slot's tokens already looked at, and handed on
    strata_lab_result res{};  // the request's numbers so far
    uint64_t next_req_id = 1u;
};

namespace {

void drop_request(strata_lab *e) {
    if (e->active) e->eng.release_slot(0u, false);
    e->eng.on_prefill_chunk = nullptr;
    e->active = false;
    e->prefilled = false;
    e->stream = strata_lab_stream::State{};
    e->max_new = 0u;
}

int fatal_error(strata_lab *e, char *err, size_t err_len, const char *what, const std::exception *x) {
    e->fatal = true;
    e->eng.on_prefill_chunk = nullptr;
    return fail(STRATA_LAB_EFATAL, err, err_len, std::string(what) + ": " + (x != nullptr ? x->what() : "unknown exception"));
}

} // namespace

extern "C" {

const char *strata_lab_version(void) { return kBuild; }

uint32_t strata_lab_api_version(void) { return STRATA_LAB_API_VERSION; }

void strata_lab_abort(void) { q38uni::g_load_abort.store(true); }

int strata_lab_open(const char *model_dir, const strata_lab_opts *opts, strata_lab **out, char *err, size_t err_len) {
    if (out == nullptr) return fail(STRATA_LAB_EINVAL, err, err_len, "out is NULL");
    *out = nullptr;
    // decode_precision was added after the 20-byte layout: an older struct ending before it is accepted and reads as 0.
    if (model_dir == nullptr || opts == nullptr || opts->struct_size < offsetof(strata_lab_opts, decode_precision))
        return fail(STRATA_LAB_EINVAL, err, err_len, "model_dir or opts missing, or opts.struct_size too small");
    const uint32_t dec_prec =
        (opts->struct_size >= offsetof(strata_lab_opts, decode_precision) + sizeof(uint32_t)) ? opts->decode_precision : 0u;
    if ((dec_prec & ~STRATA_LAB_DEC_HIFI2) != 0u)
        return fail(STRATA_LAB_EINVAL, err, err_len, "decode_precision has unknown bits");
    const uint32_t exp_budget =
        (opts->struct_size >= offsetof(strata_lab_opts, expert_budget_pct) + sizeof(uint32_t)) ? opts->expert_budget_pct : 0u;
    const uint32_t exp_spares =
        (opts->struct_size >= offsetof(strata_lab_opts, expert_spares) + sizeof(uint32_t)) ? opts->expert_spares : 0u;
    const uint32_t adapt_every =
        (opts->struct_size >= offsetof(strata_lab_opts, adapt_every) + sizeof(uint32_t)) ? opts->adapt_every : 0u;
    const uint32_t adapt_swaps =
        (opts->struct_size >= offsetof(strata_lab_opts, adapt_swaps) + sizeof(uint32_t)) ? opts->adapt_swaps : 0u;
    const char *exp_profile =
        (opts->struct_size >= offsetof(strata_lab_opts, expert_profile_path) + sizeof(const char *))
            ? opts->expert_profile_path
            : nullptr;
    if (exp_budget > 100u)
        return fail(STRATA_LAB_EINVAL, err, err_len, "expert_budget_pct must be in [0, 100]");
    if (exp_spares > 64u)
        return fail(STRATA_LAB_EINVAL, err, err_len, "expert_spares must be in [0, 64]");
    if (adapt_every != STRATA_LAB_ADAPT_OFF && adapt_every > 1024u)
        return fail(STRATA_LAB_EINVAL, err, err_len, "adapt_every must be in [0, 1024] or STRATA_LAB_ADAPT_OFF");
    if (adapt_swaps > 512u)
        return fail(STRATA_LAB_EINVAL, err, err_len, "adapt_swaps must be in [0, 512]");
    if (opts->context < 8192u || opts->context > 262144u)
        return fail(STRATA_LAB_EINVAL, err, err_len, "context must be in [8192, 262144]");
    if (opts->mtp_k > TT_BM_MAX_MTP_K) return fail(STRATA_LAB_EINVAL, err, err_len, "mtp_k must be in [0, 4]");
    if (opts->router_fmt > 1u || opts->shexp_fmt > 1u)
        return fail(STRATA_LAB_EINVAL, err, err_len, "router_fmt and shexp_fmt must be 0 or 1");
    const std::filesystem::path ttq = std::filesystem::path(model_dir) / kWeightsFile;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(ttq, ec))
        return fail(STRATA_LAB_EINVAL, err, err_len, "no " + ttq.string());
    bool expected = false;
    if (!g_open_busy.compare_exchange_strong(expected, true))
        return fail(STRATA_LAB_ESTATE, err, err_len, "an engine is already open in this process");

    std::unique_ptr<strata_lab> e;
    try {
        e = std::make_unique<strata_lab>();
    } catch (const std::exception &x) {
        g_open_busy.store(false);
        return fail(STRATA_LAB_EFATAL, err, err_len, std::string("allocation: ") + x.what());
    }
    q38srv::ServeOpts so{};
    so.backend = TtFirmwareBackend::silicon;
    so.model_dir = model_dir;
    so.max_users = 1u;
    so.max_seq_len = opts->context;
    so.mtp_k = opts->mtp_k;
    so.router_wfmt = (opts->router_fmt == 1u) ? TT_Q38_WFMT_BF16 : TT_Q38_WFMT_BFP8;
    so.sh_wfmt = (opts->shexp_fmt == 1u) ? TT_Q38_WFMT_BFP8 : TT_Q38_WFMT_BFP4;
    if ((dec_prec & STRATA_LAB_DEC_HIFI2) != 0u) {
        so.bm_flags |= TT_BM_FLAG_HIFI2;
        so.dec_flags |= TT_DEC_FLAG_HIFI2;
    }
    so.expert_budget_pct = exp_budget;
    so.expert_spares = exp_spares;
    so.adapt_every = adapt_every;
    so.adapt_swaps = adapt_swaps;
    if (exp_profile != nullptr && *exp_profile != '\0') so.expert_profile_path = exp_profile;
    so.prefix_cache_slots = 0;                      // no prefix reuse (phase C): every request starts at position 0
    so.vision_mode = q38srv::VisionMode::off;
    so.kv_bfp4 = false;                             // Track 3 prefill needs BFP8 KV (Track 3 rejects kv_bfp4)

    q38uni::g_load_abort.store(false);
    const auto t0 = Clock::now();
    try {
        e->eng.load(so, serve_blobs());
    } catch (const q38uni::LoadAborted &) {
        try { e->eng.shutdown(); } catch (...) {}
        g_open_busy.store(false);
        return fail(STRATA_LAB_EABORTED, err, err_len, "open aborted");
    } catch (const std::exception &x) {
        try { e->eng.shutdown(); } catch (...) {}
        g_open_busy.store(false);
        return fail(STRATA_LAB_EFATAL, err, err_len, std::string("open: ") + x.what());
    } catch (...) {
        try { e->eng.shutdown(); } catch (...) {}
        g_open_busy.store(false);
        return fail(STRATA_LAB_EFATAL, err, err_len, "open: unknown exception");
    }
    strata_lab_info &in = e->info;
    in.context = opts->context;
    in.vocab = TT_Q38_VOCAB;
    in.mtp_k = opts->mtp_k;
    in.users = 1u;
    in.dram_mib_per_chip = e->eng.dram_total_mb();
    in.prefill_aiclk_mhz = e->eng.prefill_aiclk_mhz();
    in.load_s = ms_since(t0) / 1000.0;
    std::snprintf(in.decode_image, sizeof(in.decode_image), "%s", e->eng.decode_on_batch_mtp() ? "batch_mtp" : "decode");
    const uintmax_t bytes = std::filesystem::file_size(ttq, ec);
    std::snprintf(in.weights, sizeof(in.weights), "%s %ju", kWeightsFile, ec ? uintmax_t(0) : bytes);
    std::snprintf(in.build, sizeof(in.build), "%s", kBuild);
    in.ple_load_s = e->eng.ple_load_s();
    in.ple_table_gib = double(e->eng.ple_table_bytes()) / double(1ull << 30);
    std::snprintf(in.ple_resident, sizeof(in.ple_resident), "%s", "anon");
    std::snprintf(in.ple_format, sizeof(in.ple_format), "%s", e->eng.ple_table_iq4_nl() ? "iq4_nl" : "bfp4");
    in.ttq_ahead_s = e->eng.ttq_ahead_s();
    *out = e.release();
    return STRATA_LAB_OK;
}

int strata_lab_get_info(const strata_lab *e, strata_lab_info *out) {
    if (e == nullptr || out == nullptr) return STRATA_LAB_EINVAL;
    *out = e->info;
    return STRATA_LAB_OK;
}

int strata_lab_get_tier_stats(const strata_lab *e, strata_lab_tier_stats *out) {
    if (e == nullptr || out == nullptr || out->struct_size < sizeof(strata_lab_tier_stats)) return STRATA_LAB_EINVAL;
    const auto &st = e->eng.host_tier_stats();
    strata_lab_tier_stats res{};
    res.struct_size = sizeof(strata_lab_tier_stats);
    res.budget_pct = st.budget_pct;
    res.resident_slots = st.resident_slots;
    res.spares = st.spares;
    res.host_arena_bytes = st.host_arena_bytes_total;
    res.picks_hit = st.picks_hit;
    res.picks_miss = st.picks_miss;
    res.unique_hit = st.unique_hit;
    res.unique_miss = st.unique_miss;
    res.swaps_total = st.swaps_total;
    res.adapt_cycles = st.adapt_cycles;
    res.swap_ms_total = st.swap_ms_total;
    res.p2p_ms_avg = e->eng.p2p_avg_ms();
    *out = res;
    return STRATA_LAB_OK;
}

int strata_lab_reset(strata_lab *e, char *err, size_t err_len) {
    if (e == nullptr) return fail(STRATA_LAB_EINVAL, err, err_len, "engine is NULL");
    if (e->fatal) return fail(STRATA_LAB_ESTATE, err, err_len, "the engine failed earlier: close it");
    try {
        drop_request(e);
    } catch (const std::exception &x) {
        return fatal_error(e, err, err_len, "reset", &x);
    } catch (...) {
        return fatal_error(e, err, err_len, "reset", nullptr);
    }
    return STRATA_LAB_OK;
}

int strata_lab_prefill(strata_lab *e, const int32_t *ids, uint32_t n_ids, uint32_t max_new, const strata_lab_sampler *sampler,
                       strata_lab_progress_fn on_progress, strata_lab_stop_fn should_stop, void *user,
                       strata_lab_result *out, char *err, size_t err_len) {
    if (e == nullptr || out == nullptr) return fail(STRATA_LAB_EINVAL, err, err_len, "engine or result is NULL");
    if (e->fatal) return fail(STRATA_LAB_ESTATE, err, err_len, "the engine failed earlier: close it");
    *out = strata_lab_result{};
    out->stop_token = -1;
    if (ids == nullptr || n_ids == 0u) return fail(STRATA_LAB_EINVAL, err, err_len, "the prompt is empty");
    if (max_new == 0u) return fail(STRATA_LAB_EINVAL, err, err_len, "max_new must be at least 1");
    if (uint64_t(n_ids) + uint64_t(max_new) > uint64_t(e->info.context))
        return fail(STRATA_LAB_EINVAL, err, err_len,
                    "prompt (" + std::to_string(n_ids) + ") + max_new (" + std::to_string(max_new) + ") exceeds the context (" +
                        std::to_string(e->info.context) + ")");
    for (uint32_t i = 0u; i < n_ids; ++i) {
        if (ids[i] < 0 || uint32_t(ids[i]) >= TT_Q38_VOCAB)
            return fail(STRATA_LAB_EINVAL, err, err_len,
                        "token id " + std::to_string(ids[i]) + " at " + std::to_string(i) + " is outside the vocabulary");
    }
    q38::SamplerParams sp{};
    if (sampler != nullptr) {
        if (!std::isfinite(sampler->temperature))
            return fail(STRATA_LAB_EINVAL, err, err_len, "sampler temperature is not finite");
        if (sampler->temperature > 0.0f) {
            if (!std::isfinite(1.0f / sampler->temperature) || !(sampler->top_p > 0.0f && sampler->top_p <= 1.0f) ||
                !(sampler->min_p >= 0.0f && sampler->min_p <= 1.0f) ||
                !(sampler->repetition_penalty > 0.0f && std::isfinite(sampler->repetition_penalty) &&
                  std::isfinite(1.0f / sampler->repetition_penalty)) ||
                !std::isfinite(sampler->presence_penalty) || !std::isfinite(sampler->frequency_penalty))
                return fail(STRATA_LAB_EINVAL, err, err_len, "sampler values out of range");
            sp.temperature = sampler->temperature;
            sp.top_k = sampler->top_k;
            sp.top_p = sampler->top_p;
            sp.min_p = sampler->min_p;
            sp.repetition_penalty = sampler->repetition_penalty;
            sp.presence_penalty = sampler->presence_penalty;
            sp.frequency_penalty = sampler->frequency_penalty;
            sp.seed = sampler->seed;
        }
    }

    try {
        drop_request(e);
    } catch (const std::exception &x) {
        return fatal_error(e, err, err_len, "reset before prefill", &x);
    } catch (...) {
        return fatal_error(e, err, err_len, "reset before prefill", nullptr);
    }
    q38srv::ParsedRequest req{};
    req.req_id = e->next_req_id++;
    req.is_chat = false;
    req.stream = false;
    req.include_usage = false;
    req.ignore_eos = true;              // stop ids are this library's (strata_lab_decode), so the stop token is known
    req.enable_thinking = false;
    req.max_tokens = max_new;
    req.sampler = sp;
    req.prompt_tokens.assign(ids, ids + n_ids);
    req.arrive_time = Clock::now();

    e->max_new = max_new;
    e->res = strata_lab_result{};
    e->res.stop_token = -1;
    auto poll_stop = [&]() { return should_stop != nullptr && should_stop(user) != 0; };
    e->eng.on_prefill_chunk = [&](uint32_t done) {
        if (on_progress != nullptr) on_progress(user, std::min(done, n_ids), n_ids);
        if (poll_stop()) throw PrefillCancelled{};
    };
    const auto t0 = Clock::now();
    try {
        e->active = true;
        e->eng.admit_request(0u, std::move(req));
        q38srv::ActiveSlot &s = e->eng.slot(0u);
        while (s.gen_tokens.empty() && !s.finished) {   // a short prompt runs in-band, one token a step; a sampled one ends here
            if (poll_stop()) throw PrefillCancelled{};
            e->eng.step_active();
            if (on_progress != nullptr) on_progress(user, std::min(s.pos, n_ids), n_ids);
        }
        e->eng.on_prefill_chunk = nullptr;
        e->prefilled = true;
    } catch (const PrefillCancelled &) {
        e->res.prompt_ms = ms_since(t0);
        e->res.finish = STRATA_LAB_FINISH_CANCEL;
        try {
            drop_request(e);
        } catch (const std::exception &x) {
            return fatal_error(e, err, err_len, "dropping a cancelled prefill", &x);
        } catch (...) {
            return fatal_error(e, err, err_len, "dropping a cancelled prefill", nullptr);
        }
        *out = e->res;
        return STRATA_LAB_OK;
    } catch (const std::exception &x) {
        return fatal_error(e, err, err_len, "prefill", &x);
    } catch (...) {
        return fatal_error(e, err, err_len, "prefill", nullptr);
    }
    e->res.prompt_ms = ms_since(t0);
    *out = e->res;
    return STRATA_LAB_OK;
}

int strata_lab_decode(strata_lab *e, const int32_t *stop_ids, uint32_t n_stop, strata_lab_token_fn on_token,
                      strata_lab_stop_fn should_stop, uint32_t poll_ms, void *user, strata_lab_result *out, char *err,
                      size_t err_len) {
    if (e == nullptr || out == nullptr) return fail(STRATA_LAB_EINVAL, err, err_len, "engine or result is NULL");
    if (e->fatal) return fail(STRATA_LAB_ESTATE, err, err_len, "the engine failed earlier: close it");
    if (!e->active || !e->prefilled) return fail(STRATA_LAB_ESTATE, err, err_len, "decode without a finished prefill");
    if (n_stop > 0u && stop_ids == nullptr) return fail(STRATA_LAB_EINVAL, err, err_len, "stop_ids is NULL");
    const std::vector<int32_t> stops(stop_ids, stop_ids + n_stop);
    const auto t0 = Clock::now();
    auto last_poll = t0;
    strata_lab_result &r = e->res;
    r.finish = STRATA_LAB_FINISH_LENGTH;
    try {
        q38srv::ActiveSlot &s = e->eng.slot(0u);
        for (;;) {
            const strata_lab_stream::End end = strata_lab_stream::pass_tokens(
                s.gen_tokens, e->stream, stops, e->max_new, r.stop_token, [&](int32_t tok) {
                    if (on_token != nullptr) on_token(user, tok);
                });
            r.generated = e->stream.generated;
            if (end == strata_lab_stream::End::stop) {
                r.finish = STRATA_LAB_FINISH_STOP;
                break;
            }
            if (end == strata_lab_stream::End::length) break;
            if (s.finished) break;                      // max_new reached inside tt-lab, or the context is full
            if (should_stop != nullptr && (poll_ms == 0u || ms_since(last_poll) >= double(poll_ms))) {
                last_poll = Clock::now();
                if (should_stop(user) != 0) {
                    r.finish = STRATA_LAB_FINISH_CANCEL;
                    break;
                }
            }
            e->eng.step_active();
        }
        r.drafts_offered = s.drafts_offered;
        r.drafts_accepted = s.drafts_accepted;
        r.decode_ms = ms_since(t0);
        drop_request(e);
    } catch (const std::exception &x) {
        return fatal_error(e, err, err_len, "decode", &x);
    } catch (...) {
        return fatal_error(e, err, err_len, "decode", nullptr);
    }
    *out = r;
    return STRATA_LAB_OK;
}

int strata_lab_close(strata_lab *e, char *err, size_t err_len) {
    if (e == nullptr) return STRATA_LAB_OK;
    std::string msg;
    try {
        e->eng.on_prefill_chunk = nullptr;
        e->eng.shutdown();
    } catch (const std::exception &x) {
        msg = std::string("close: ") + x.what();
    } catch (...) {
        msg = "close: unknown exception";
    }
    delete e;
    g_open_busy.store(false);
    return msg.empty() ? STRATA_LAB_OK : fail(STRATA_LAB_EFATAL, err, err_len, msg);
}

} // extern "C"
