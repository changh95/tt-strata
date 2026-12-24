// SPDX-License-Identifier: Apache-2.0
// strata_lab.cpp: the C API of strata_lab.h over tt-lab's UnifiedEngine (src/qwen38_engine.h), 1..8 user slots, ids in and out.
// Built by rules.py as _out/libstrata_lab.so with tt-lab's own flags (and -fPIC).
#include "strata_lab.h"
#include "strata_lab_stream.h"

#include "qwen38_engine.h"
#include "strata_lab_ds41.h"

#include <fcntl.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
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

constexpr const char *kBuild = "tt-lab 719936ff + strata capi v4";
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

// API version 2: a request of strata_lab_submit, queued until a slot is free.
struct Pending {
    uint64_t rid = 0u;
    uint32_t max_new = 0u;
    std::vector<int32_t> ids;
    std::vector<int32_t> stops;
    q38::SamplerParams sp{};
    std::string cache_key;
};

// API version 2: the C API's view of an admitted request in user slot u (tt-lab's ActiveSlot holds the rest).
struct SlotReq {
    bool used = false;
    uint64_t rid = 0u;
    uint32_t max_new = 0u;
    uint32_t n_prompt = 0u;
    uint32_t last_progress = 0u;
    bool first = false;                 // its first generated token exists
    uint32_t pending_end = 0u;          // Q-L C3: an end found while another prompt was read (1 + strata_lab_finish), applied after
    std::vector<int32_t> stops;
    strata_lab_stream::State stream{};
    strata_lab_result res{};
    Clock::time_point t_admit{}, t_first{};
};

enum Mode : int { kModeNone = 0, kModeOne = 1, kModeMulti = 2 };

} // namespace

struct strata_lab {
    q38srv::UnifiedEngine eng;
    std::unique_ptr<strata_lab_ds41::Api> ds; // tt-strata Q-D D4a: DeepSeek-V4.1-Flash (one user); eng stays unused then
    strata_lab_info info{};
    std::atomic<bool> fatal{false}; // a device or runtime failure: only close is allowed
    std::atomic<int> mode{kModeNone}; // one-user calls (prefill/decode) or submit/step: fixed by the first call
    uint32_t users = 1u;
    uint32_t interleave_rounds = 2u;    // Q-L C3
    // one-user mode (API version 1)
    bool active = false;      // a request was admitted and not released
    bool prefilled = false;   // its first generated token exists
    uint32_t max_new = 0u;
    strata_lab_stream::State stream{}; // the slot's tokens already looked at, and handed on
    strata_lab_result res{};  // the request's numbers so far
    uint64_t next_req_id = 1u;
    std::vector<int32_t> last_conv; // Q-L C2-3: the last one-user request's prompt and the tokens its client got (SAVE's choice)
    std::vector<int32_t> cur_prompt;
    size_t last_prompt_len = 0u, cur_prompt_len = 0u;
    // API version 2: the driving thread's slots; the queue, the live rids and the cancels are shared with submit/cancel (mu)
    std::vector<SlotReq> sreq;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Pending> pending;
    std::unordered_set<uint64_t> live;
    std::unordered_set<uint64_t> cancels;
};

namespace {

// save: keep the request's prompt and reply in the prefix cache (tt-lab's release_slot; nothing happens when the cache is off).
void drop_request(strata_lab *e, bool save = false) {
    if (e->active) e->eng.release_slot(0u, save);
    e->eng.on_prefill_chunk = nullptr;
    e->active = false;
    e->prefilled = false;
    e->stream = strata_lab_stream::State{};
    e->max_new = 0u;
}

// Claims the engine for one way of driving it (one-user calls or submit/step); false if it is already used the other way.
bool claim_mode(strata_lab *e, int want) {
    int cur = kModeNone;
    if (e->mode.compare_exchange_strong(cur, want)) return true;
    return cur == want;
}

// The checks every request gets (one-user prefill and submit alike). Returns "" or the reason.
std::string check_request(const strata_lab *e, const int32_t *ids, uint32_t n_ids, uint32_t max_new) {
    if (ids == nullptr || n_ids == 0u) return "the prompt is empty";
    if (max_new == 0u) return "max_new must be at least 1";
    if (uint64_t(n_ids) + uint64_t(max_new) > uint64_t(e->info.context))
        return "prompt (" + std::to_string(n_ids) + ") + max_new (" + std::to_string(max_new) + ") exceeds the context (" +
               std::to_string(e->info.context) + ")";
    for (uint32_t i = 0u; i < n_ids; ++i) {
        if (ids[i] < 0 || uint32_t(ids[i]) >= TT_Q38_VOCAB)
            return "token id " + std::to_string(ids[i]) + " at " + std::to_string(i) + " is outside the vocabulary";
    }
    return {};
}

// strata_lab_sampler -> tt-lab's SamplerParams (greedy when sampler is NULL or temperature <= 0). Returns "" or the reason.
std::string to_sampler(const strata_lab_sampler *sampler, q38::SamplerParams &sp) {
    sp = q38::SamplerParams{};
    if (sampler == nullptr) return {};
    if (!std::isfinite(sampler->temperature)) return "sampler temperature is not finite";
    if (sampler->temperature > 0.0f) {
        if (!std::isfinite(1.0f / sampler->temperature) || !(sampler->top_p > 0.0f && sampler->top_p <= 1.0f) ||
            !(sampler->min_p >= 0.0f && sampler->min_p <= 1.0f) ||
            !(sampler->repetition_penalty > 0.0f && std::isfinite(sampler->repetition_penalty) &&
              std::isfinite(1.0f / sampler->repetition_penalty)) ||
            !std::isfinite(sampler->presence_penalty) || !std::isfinite(sampler->frequency_penalty))
            return "sampler values out of range";
        sp.temperature = sampler->temperature;
        sp.top_k = sampler->top_k;
        sp.top_p = sampler->top_p;
        sp.min_p = sampler->min_p;
        sp.repetition_penalty = sampler->repetition_penalty;
        sp.presence_penalty = sampler->presence_penalty;
        sp.frequency_penalty = sampler->frequency_penalty;
        sp.seed = sampler->seed;
    }
    return {};
}

q38srv::ParsedRequest make_request(strata_lab *e, std::vector<int32_t> &&ids, uint32_t max_new, const q38::SamplerParams &sp,
                                   std::string cache_key) {
    q38srv::ParsedRequest req{};
    req.req_id = e->next_req_id++;
    req.is_chat = false;
    req.stream = false;
    req.include_usage = false;
    req.ignore_eos = true;              // stop ids are this library's, so the stop token is known
    req.enable_thinking = false;
    req.max_tokens = max_new;
    req.sampler = sp;
    req.prompt_tokens = std::move(ids);
    req.cache_key = std::move(cache_key);
    req.arrive_time = Clock::now();
    return req;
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
    if (strata_lab_ds41::present(model_dir)) {                       // tt-strata Q-D D4a: DeepSeek-V4.1-Flash
        bool expected = false;
        if (!g_open_busy.compare_exchange_strong(expected, true))
            return fail(STRATA_LAB_ESTATE, err, err_len, "an engine is already open in this process");
        std::unique_ptr<strata_lab> e;
        try {
            e = std::make_unique<strata_lab>();
            e->ds = std::make_unique<strata_lab_ds41::Api>();
            const std::string why = e->ds->open(model_dir, opts, e->info);
            if (!why.empty()) {
                e.reset();
                g_open_busy.store(false);
                return fail(STRATA_LAB_EINVAL, err, err_len, why);
            }
            e->users = e->info.users;
        } catch (const std::exception &x) {
            e.reset();
            g_open_busy.store(false);
            return fail(STRATA_LAB_EFATAL, err, err_len, std::string("DeepSeek open: ") + x.what());
        } catch (...) {
            e.reset();
            g_open_busy.store(false);
            return fail(STRATA_LAB_EFATAL, err, err_len, "DeepSeek open: unknown exception");
        }
        std::snprintf(e->info.build, sizeof(e->info.build), "%s", kBuild);
        *out = e.release();
        return STRATA_LAB_OK;
    }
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
    const uint32_t users_in =
        (opts->struct_size >= offsetof(strata_lab_opts, users) + sizeof(uint32_t)) ? opts->users : 0u;
    const int32_t prefix_slots =
        (opts->struct_size >= offsetof(strata_lab_opts, prefix_slots) + sizeof(int32_t)) ? opts->prefix_slots : 0;
    const uint32_t users = (users_in == 0u) ? 1u : users_in;
    if (users > TT_BM_MAX_BATCH) return fail(STRATA_LAB_EINVAL, err, err_len, "users must be in [0, 8]");
    if (prefix_slots < -1 || prefix_slots > 48)
        return fail(STRATA_LAB_EINVAL, err, err_len, "prefix_slots must be -1 (auto), 0 (off) or 1..48");
    const uint32_t ram_mib =
        (opts->struct_size >= offsetof(strata_lab_opts, prefix_ram_mib) + sizeof(uint32_t)) ? opts->prefix_ram_mib : 0u;
    const uint32_t spill_min =
        (opts->struct_size >= offsetof(strata_lab_opts, prefix_spill_min) + sizeof(uint32_t)) ? opts->prefix_spill_min : 0u;
    if (ram_mib > 0u && prefix_slots == 0)
        return fail(STRATA_LAB_EINVAL, err, err_len, "prefix_ram_mib needs the prefix cache (prefix_slots -1 or 1..48)");
    if (ram_mib > (1u << 20)) return fail(STRATA_LAB_EINVAL, err, err_len, "prefix_ram_mib must be at most 1 TiB");
    const uint32_t ssd_mib =
        (opts->struct_size >= offsetof(strata_lab_opts, prefix_ssd_mib) + sizeof(uint32_t)) ? opts->prefix_ssd_mib : 0u;
    const char *ssd_dir =
        (opts->struct_size >= offsetof(strata_lab_opts, prefix_ssd_dir) + sizeof(const char *)) ? opts->prefix_ssd_dir : nullptr;
    if (ssd_mib > 0u && (ram_mib == 0u || ssd_dir == nullptr || *ssd_dir == '\0'))
        return fail(STRATA_LAB_EINVAL, err, err_len, "prefix_ssd_mib needs prefix_ram_mib and prefix_ssd_dir");
    std::error_code ec_dir;
    if (ssd_mib > 0u && !std::filesystem::is_directory(ssd_dir, ec_dir))
        return fail(STRATA_LAB_EINVAL, err, err_len, std::string("prefix_ssd_dir ") + ssd_dir + " is not a directory");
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
    so.max_users = users;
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
    so.prefix_cache_slots = prefix_slots;           // 0: off, every request starts at position 0 (Q-L C1 turns it on)
    so.prefix_ram_bytes = uint64_t(ram_mib) << 20;  // Q-L C2-1: the host-RAM tier (0: off)
    so.prefix_spill_min = (spill_min == 0u) ? 2048u : spill_min;
    so.prefix_ssd_bytes = uint64_t(ssd_mib) << 20;  // Q-L C2-2: the SSD tier (0: off)
    const uint32_t seg =
        (opts->struct_size >= offsetof(strata_lab_opts, prefill_segment) + sizeof(uint32_t)) ? opts->prefill_segment : 0u;
    const uint32_t rounds =
        (opts->struct_size >= offsetof(strata_lab_opts, interleave_rounds) + sizeof(uint32_t)) ? opts->interleave_rounds : 0u;
    if (ssd_mib > 0u) so.prefix_ssd_dir = ssd_dir;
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
    in.users = users;
    e->users = users;
    e->eng.set_prefill_segment(seg);    // Q-L C3 (0: off)
    e->interleave_rounds = (rounds == 0u) ? 2u : std::min(rounds, 16u);
    e->sreq.resize(users);
    const q38uni::DramBudgetBreakdown &bud = e->eng.dram_budget();
    in.wt_slots_mib = bud.weights_and_slots_mb;
    in.prefix_snap_slots = bud.snap_slots;
    in.prefix_kv_pages = bud.kv_pages;
    in.prefix_mib = bud.prefix_gdn_mb + bud.prefix_kv_mb;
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
    std::snprintf(in.model, sizeof(in.model), "%s", "qwen3.8-flash-next");
    in.n_eos = 2u;
    in.eos_ids[0] = 248046;
    in.eos_ids[1] = 248044;
    in.max_users = in.users;
    in.prefill_min = 0u;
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
    if (e->ds) {                                                      // DeepSeek: no Qwen host tier
        *out = strata_lab_tier_stats{};
        out->struct_size = sizeof(strata_lab_tier_stats);
        return STRATA_LAB_OK;
    }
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
    if (e->mode.load() == kModeMulti) return fail(STRATA_LAB_ESTATE, err, err_len, "reset is a one-user call (cancel the rids)");
    if (e->ds) {
        e->ds->reset();
        return STRATA_LAB_OK;
    }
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
    if (e->ds) {                                                      // DeepSeek (one-user call)
        if (e->users != 1u || !claim_mode(e, kModeOne))
            return fail(STRATA_LAB_ESTATE, err, err_len, "prefill is a one-user call (users 1, no submit/step on this engine)");
        SamplingParams sp{};
        if (const std::string why = e->ds->check(ids, n_ids, max_new, sampler, sp); !why.empty())
            return fail(STRATA_LAB_EINVAL, err, err_len, why);
        try {
            e->ds->prefill(ids, n_ids, max_new, sp, on_progress, should_stop, user, *out);
        } catch (const std::exception &x) {
            return fatal_error(e, err, err_len, "prefill", &x);
        } catch (...) {
            return fatal_error(e, err, err_len, "prefill", nullptr);
        }
        return STRATA_LAB_OK;
    }
    if (e->users != 1u || !claim_mode(e, kModeOne))
        return fail(STRATA_LAB_ESTATE, err, err_len, "prefill is a one-user call (users 1, no submit/step on this engine)");
    if (const std::string why = check_request(e, ids, n_ids, max_new); !why.empty())
        return fail(STRATA_LAB_EINVAL, err, err_len, why);
    q38::SamplerParams sp{};
    if (const std::string why = to_sampler(sampler, sp); !why.empty()) return fail(STRATA_LAB_EINVAL, err, err_len, why);

    try {
        drop_request(e);
    } catch (const std::exception &x) {
        return fatal_error(e, err, err_len, "reset before prefill", &x);
    } catch (...) {
        return fatal_error(e, err, err_len, "reset before prefill", nullptr);
    }
    q38srv::ParsedRequest req = make_request(e, std::vector<int32_t>(ids, ids + n_ids), max_new, sp, std::string());
    e->cur_prompt.assign(ids, ids + n_ids);
    e->cur_prompt_len = n_ids;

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
        e->res.reused = uint32_t(s.cached_prefix_tokens);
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
    if (e->ds) {                                                      // DeepSeek (one user)
        if (!e->ds->ready_to_decode()) return fail(STRATA_LAB_ESTATE, err, err_len, "decode without a finished prefill");
        if (n_stop > 0u && stop_ids == nullptr) return fail(STRATA_LAB_EINVAL, err, err_len, "stop_ids is NULL");
        try {
            e->ds->decode(stop_ids, n_stop, on_token, should_stop, poll_ms, user, *out);
        } catch (const std::exception &x) {
            return fatal_error(e, err, err_len, "decode", &x);
        } catch (...) {
            return fatal_error(e, err, err_len, "decode", nullptr);
        }
        return STRATA_LAB_OK;
    }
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
                    e->cur_prompt.push_back(tok);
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
        r.reused = uint32_t(s.cached_prefix_tokens);
        r.decode_ms = ms_since(t0);
        if (r.finish == STRATA_LAB_FINISH_STOP && r.stop_token >= 0) e->cur_prompt.push_back(r.stop_token);
        e->last_conv.swap(e->cur_prompt); // the conversation the client holds now (the server counts the stop token)
        e->last_prompt_len = e->cur_prompt_len;
        e->cur_prompt.clear();
        // save only with the cache on: tt-lab's release_slot would switch from the prefill image first even with it off
        drop_request(e, r.finish != STRATA_LAB_FINISH_CANCEL && e->eng.prefix_cache().enabled());
    } catch (const std::exception &x) {
        return fatal_error(e, err, err_len, "decode", &x);
    } catch (...) {
        return fatal_error(e, err, err_len, "decode", nullptr);
    }
    *out = r;
    return STRATA_LAB_OK;
}

} // extern "C"

// ---- API version 2 ---------------------------------------------------------------------------------------------------------------

namespace {

template <class Emit>
void finish_slot(strata_lab *e, uint32_t u, uint32_t finish, Emit &&emit) {
    SlotReq &r = e->sreq[u];
    q38srv::ActiveSlot &s = e->eng.slot(u);
    r.res.finish = finish;
    r.res.generated = r.stream.generated;
    r.res.drafts_offered = s.drafts_offered;
    r.res.drafts_accepted = s.drafts_accepted;
    r.res.reused = uint32_t(s.cached_prefix_tokens);
    if (r.first) r.res.decode_ms = ms_since(r.t_first);
    else r.res.prompt_ms = ms_since(r.t_admit);
    strata_lab_event ev{};
    ev.kind = STRATA_LAB_EV_DONE;
    ev.slot = u;
    ev.rid = r.rid;
    ev.token = -1;
    ev.result = r.res;
    const uint64_t rid = r.rid;
    r = SlotReq{};
    // a cancel saves nothing; with the cache off nothing is saved (and no image switch happens)
    e->eng.release_slot(u, finish != STRATA_LAB_FINISH_CANCEL && e->eng.prefix_cache().enabled());
    {
        std::lock_guard<std::mutex> lk(e->mu);
        e->live.erase(rid);
        e->cancels.erase(rid);
    }
    emit(ev);
}

// Reports slot u's new prompt progress and tokens, and ends it on a stop id, max_new or tt-lab's own end (length, context).
template <class Emit>
void harvest(strata_lab *e, uint32_t u, Emit &&emit, bool defer_end = false) {
    SlotReq &r = e->sreq[u];
    if (!r.used) return;
    if (r.pending_end != 0u) { // Q-L C3: its end was found while another prompt was read
        if (!defer_end) finish_slot(e, u, r.pending_end - 1u, emit);
        return;
    }
    q38srv::ActiveSlot &s = e->eng.slot(u);
    if (s.gen_tokens.empty()) {
        const uint32_t done = std::min(s.pos, r.n_prompt);
        if (done != r.last_progress) {
            r.last_progress = done;
            strata_lab_event ev{};
            ev.kind = STRATA_LAB_EV_PROGRESS;
            ev.slot = u;
            ev.rid = r.rid;
            ev.token = -1;
            ev.done = done;
            ev.total = r.n_prompt;
            emit(ev);
        }
    } else if (!r.first) {
        r.first = true;
        r.t_first = Clock::now();
        r.res.prompt_ms = std::chrono::duration<double, std::milli>(r.t_first - r.t_admit).count();
    }
    const strata_lab_stream::End end =
        strata_lab_stream::pass_tokens(s.gen_tokens, r.stream, r.stops, r.max_new, r.res.stop_token, [&](int32_t tok) {
            strata_lab_event ev{};
            ev.kind = STRATA_LAB_EV_TOKEN;
            ev.slot = u;
            ev.rid = r.rid;
            ev.token = tok;
            emit(ev);
        });
    uint32_t fin = UINT32_MAX;
    if (end == strata_lab_stream::End::stop) fin = STRATA_LAB_FINISH_STOP;
    else if (end == strata_lab_stream::End::length || s.finished || !s.active) fin = STRATA_LAB_FINISH_LENGTH;
    if (fin == UINT32_MAX) return;
    if (defer_end) r.pending_end = fin + 1u; // released after the admission (its tokens are all out)
    else finish_slot(e, u, fin, emit);
}

// With no slot active: wait up to 15 ms (4 ms without a new arrival) for the queue to fill the free slots, so that cold arrivals
// are admitted together (tt-lab's serve loop does the same before admit_batch).
void coalesce(strata_lab *e, size_t n_free) {
    const auto hard_end = Clock::now() + std::chrono::milliseconds(15);
    auto quiet_end = Clock::now() + std::chrono::milliseconds(4);
    std::unique_lock<std::mutex> lk(e->mu);
    size_t seen = e->pending.size();
    while (e->pending.size() < n_free) {
        const auto until = std::min(hard_end, quiet_end);
        if (Clock::now() >= until) break;
        e->cv.wait_until(lk, until, [&] { return e->pending.size() != seen; });
        if (e->pending.size() != seen) {
            seen = e->pending.size();
            quiet_end = Clock::now() + std::chrono::milliseconds(4);
        }
    }
}

} // namespace

extern "C" {

int strata_lab_submit(strata_lab *e, const strata_lab_request *rq, char *err, size_t err_len) {
    if (e == nullptr || rq == nullptr) return fail(STRATA_LAB_EINVAL, err, err_len, "engine or request is NULL");
    if (rq->struct_size < sizeof(strata_lab_request)) return fail(STRATA_LAB_EINVAL, err, err_len, "request.struct_size too small");
    if (e->fatal) return fail(STRATA_LAB_ESTATE, err, err_len, "the engine failed earlier: close it");
    if (!claim_mode(e, kModeMulti))
        return fail(STRATA_LAB_ESTATE, err, err_len, "this engine is driven by prefill/decode (one-user calls)");
    if (e->ds) {                                                      // D4b: DeepSeek multi-user (1..4)
        try {
            const std::string why = e->ds->submit(rq);
            if (!why.empty()) return fail(STRATA_LAB_EINVAL, err, err_len, why);
        } catch (const std::exception &x) {
            return fail(STRATA_LAB_EINVAL, err, err_len, std::string("submit: ") + x.what());
        }
        return STRATA_LAB_OK;
    }
    if (const std::string why = check_request(e, rq->ids, rq->n_ids, rq->max_new); !why.empty())
        return fail(STRATA_LAB_EINVAL, err, err_len, why);
    if (rq->n_stop > 0u && rq->stop_ids == nullptr) return fail(STRATA_LAB_EINVAL, err, err_len, "stop_ids is NULL");
    Pending p{};
    if (const std::string why = to_sampler(&rq->sampler, p.sp); !why.empty()) return fail(STRATA_LAB_EINVAL, err, err_len, why);
    p.rid = rq->rid;
    p.max_new = rq->max_new;
    try {
        p.ids.assign(rq->ids, rq->ids + rq->n_ids);
        if (rq->n_stop > 0u) p.stops.assign(rq->stop_ids, rq->stop_ids + rq->n_stop);
        if (rq->cache_key != nullptr) p.cache_key = rq->cache_key;
        std::lock_guard<std::mutex> lk(e->mu);
        if (e->live.count(p.rid) != 0u)
            return fail(STRATA_LAB_EINVAL, err, err_len, "rid " + std::to_string(p.rid) + " is in use");
        e->live.insert(p.rid);
        e->pending.push_back(std::move(p));
    } catch (const std::exception &x) {
        return fail(STRATA_LAB_EINVAL, err, err_len, std::string("submit: ") + x.what());
    }
    e->cv.notify_all();
    return STRATA_LAB_OK;
}

int strata_lab_cancel(strata_lab *e, uint64_t rid) {
    if (e == nullptr) return STRATA_LAB_EINVAL;
    if (e->ds) {
        try {
            e->ds->cancel(rid);
        } catch (...) {
            return STRATA_LAB_EINVAL;
        }
        return STRATA_LAB_OK;
    }
    try {
        std::lock_guard<std::mutex> lk(e->mu);
        if (e->live.count(rid) != 0u) e->cancels.insert(rid);
    } catch (...) {
        return STRATA_LAB_EINVAL;
    }
    e->cv.notify_all();
    return STRATA_LAB_OK;
}

int strata_lab_plan(strata_lab *e, const int32_t *ids, uint32_t n_ids, const char *cache_key, uint32_t *reuse_out) {
    if (e == nullptr || reuse_out == nullptr) return STRATA_LAB_EINVAL;
    *reuse_out = 0u;
    if (e->fatal) return STRATA_LAB_ESTATE;
    if (e->ds) {                                                      // Q-D D4c: DeepSeek host-RAM + SSD prefix cache
        if (ids == nullptr || n_ids < 2u) return STRATA_LAB_OK;
        try {
            *reuse_out = e->ds->plan(ids, n_ids, cache_key);
        } catch (...) {
            return STRATA_LAB_EINVAL;
        }
        return STRATA_LAB_OK;
    }
    if (ids == nullptr || n_ids < 2u || !e->eng.prefix_cache().enabled()) return STRATA_LAB_OK;
    try {
        const std::vector<int32_t> toks(ids, ids + n_ids);
        // the GDDR6 match, or a host-RAM entry the admission would write back (Q-L C2-1)
        *reuse_out = uint32_t(e->eng.plan_prefix(toks, cache_key != nullptr ? std::string(cache_key) : std::string()));
    } catch (...) {
        return STRATA_LAB_EINVAL;
    }
    return STRATA_LAB_OK;
}

int strata_lab_step(strata_lab *e, strata_lab_event_fn on_event, void *user, uint32_t wait_ms, uint32_t *active_out,
                    uint32_t *queued_out, char *err, size_t err_len) {
    if (e == nullptr) return fail(STRATA_LAB_EINVAL, err, err_len, "engine is NULL");
    if (e->fatal) return fail(STRATA_LAB_ESTATE, err, err_len, "the engine failed earlier: close it");
    if (!claim_mode(e, kModeMulti))
        return fail(STRATA_LAB_ESTATE, err, err_len, "this engine is driven by prefill/decode (one-user calls)");
    if (e->ds) {                                                      // D4b: DeepSeek multi-user (1..4)
        try {
            e->ds->step(on_event, user, wait_ms, active_out, queued_out);
        } catch (const std::exception &x) {
            return fatal_error(e, err, err_len, "step", &x);
        } catch (...) {
            return fatal_error(e, err, err_len, "step", nullptr);
        }
        return STRATA_LAB_OK;
    }
    auto emit = [&](const strata_lab_event &ev) {
        if (on_event != nullptr) on_event(user, &ev);
    };
    try {
        // 0. nothing to do: wait for a submit (or a cancel) up to wait_ms
        {
            std::unique_lock<std::mutex> lk(e->mu);
            if (e->eng.active_count() == 0u && e->pending.empty() && e->cancels.empty() && wait_ms > 0u)
                e->cv.wait_for(lk, std::chrono::milliseconds(wait_ms),
                               [&] { return !e->pending.empty() || !e->cancels.empty(); });
        }
        // 1. cancels: a queued request ends without a slot; an admitted one is released without saving
        std::vector<Pending> dropped;
        std::vector<uint32_t> cancel_slots;
        {
            std::lock_guard<std::mutex> lk(e->mu);
            for (auto it = e->cancels.begin(); it != e->cancels.end();) {
                const uint64_t rid = *it;
                auto pit = std::find_if(e->pending.begin(), e->pending.end(), [&](const Pending &p) { return p.rid == rid; });
                if (pit != e->pending.end()) {
                    dropped.push_back(std::move(*pit));
                    e->pending.erase(pit);
                    e->live.erase(rid);
                    it = e->cancels.erase(it);
                    continue;
                }
                bool found = false;
                for (uint32_t u = 0u; u < e->users; ++u) {
                    if (e->sreq[u].used && e->sreq[u].rid == rid) {
                        cancel_slots.push_back(u);
                        found = true;
                        break;
                    }
                }
                if (found) ++it;            // finish_slot erases it
                else it = e->cancels.erase(it); // ended already
            }
        }
        for (const Pending &p : dropped) {
            strata_lab_event ev{};
            ev.kind = STRATA_LAB_EV_DONE;
            ev.slot = UINT32_MAX;
            ev.rid = p.rid;
            ev.token = -1;
            ev.result.finish = STRATA_LAB_FINISH_CANCEL;
            ev.result.stop_token = -1;
            emit(ev);
        }
        for (uint32_t u : cancel_slots) finish_slot(e, u, STRATA_LAB_FINISH_CANCEL, emit);

        // 2. admissions into free slots, oldest first
        size_t n_free = 0u;
        for (uint32_t u = 0u; u < e->users; ++u) n_free += e->sreq[u].used ? 0u : 1u;
        bool have_pending = false;
        {
            std::lock_guard<std::mutex> lk(e->mu);
            have_pending = !e->pending.empty();
        }
        if (n_free > 0u && have_pending) {
            if (e->users > 1u && e->eng.active_count() == 0u) coalesce(e, n_free);
            // Q-L C3: with segments on and users decoding, admit one request at a time (its long read interleaves with them)
            const size_t take_max = (e->eng.prefill_segment() > 0u && e->eng.active_count() > 0u) ? size_t(1u) : n_free;
            std::vector<Pending> take;
            {
                std::lock_guard<std::mutex> lk(e->mu);
                while (!e->pending.empty() && take.size() < take_max) {
                    take.push_back(std::move(e->pending.front()));
                    e->pending.pop_front();
                }
            }
            std::vector<std::pair<uint32_t, q38srv::ParsedRequest>> batch;
            std::vector<uint32_t> us;
            for (Pending &p : take) {
                uint32_t u = 0u;
                while (u < e->users && (e->sreq[u].used || e->eng.slot(u).active)) ++u;
                if (u >= e->users) throw std::logic_error("no free slot for an admission");
                SlotReq &r = e->sreq[u];
                r = SlotReq{};
                r.used = true;
                r.rid = p.rid;
                r.max_new = p.max_new;
                r.n_prompt = uint32_t(p.ids.size());
                r.stops = std::move(p.stops);
                r.res.stop_token = -1;
                r.t_admit = Clock::now();
                batch.emplace_back(u, make_request(e, std::move(p.ids), p.max_new, p.sp, std::move(p.cache_key)));
                us.push_back(u);
            }
            const bool alone = (batch.size() == 1u);
            e->eng.on_prefill_chunk = [&](uint32_t done) {
                const uint32_t u = e->eng.prefill_chunk_slot;
                if (u >= e->users || !e->sreq[u].used) return;
                SlotReq &r = e->sreq[u];
                strata_lab_event ev{};
                ev.kind = STRATA_LAB_EV_PROGRESS;
                ev.slot = u;
                ev.rid = r.rid;
                ev.token = -1;
                ev.done = std::min(done, r.n_prompt);
                ev.total = r.n_prompt;
                r.last_progress = ev.done;
                emit(ev);
                if (alone) {  // only a lone admission can stop between its chunks (a packed one leaves no partial state behind)
                    bool c = false;
                    {
                        std::lock_guard<std::mutex> lk(e->mu);
                        c = e->cancels.count(r.rid) != 0u;
                    }
                    if (c) throw PrefillCancelled{};
                }
            };
            if (e->eng.prefill_segment() > 0u && alone) {
                e->eng.on_interleave = [&](uint32_t adm) {
                    uint32_t skip = 1u << adm;
                    for (uint32_t v = 0u; v < e->users; ++v)
                        if (e->sreq[v].used && e->sreq[v].pending_end != 0u) skip |= 1u << v;
                    for (uint32_t k = 0u; k < e->interleave_rounds; ++k) e->eng.step_others(skip);
                    // a request that ends here ends now (its DONE and slot): the batch_mtp image is up, the read's state is in DRAM
                    // (queue303: a stop deferred to the admission's end reached its client 3.9 s late)
                    for (uint32_t v = 0u; v < e->users; ++v)
                        if (v != adm) harvest(e, v, emit, false);
                };
            }
            try {
                e->eng.admit_batch(batch);
            } catch (const PrefillCancelled &) {
                e->eng.on_prefill_chunk = nullptr;
                finish_slot(e, us[0], STRATA_LAB_FINISH_CANCEL, emit);
            }
            e->eng.on_prefill_chunk = nullptr;
            e->eng.on_interleave = nullptr;
            for (uint32_t u : us) {
                if (!e->sreq[u].used) continue;
                strata_lab_event ev{};
                ev.kind = STRATA_LAB_EV_ADMIT;
                ev.slot = u;
                ev.rid = e->sreq[u].rid;
                ev.token = -1;
                ev.result.stop_token = -1;
                ev.result.reused = uint32_t(e->eng.slot(u).cached_prefix_tokens);
                emit(ev);
                harvest(e, u, emit);
            }
        }

        // 3. one round of every active slot (in-band prompt steps and MTP rounds alike)
        bool any = false;
        for (uint32_t u = 0u; u < e->users; ++u) {
            const q38srv::ActiveSlot &s = e->eng.slot(u);
            if (e->sreq[u].used && s.active && !s.finished) any = true;
        }
        if (any) e->eng.step_active();
        // 4. tokens and ends
        for (uint32_t u = 0u; u < e->users; ++u) harvest(e, u, emit);

        uint32_t n_act = 0u;
        for (uint32_t u = 0u; u < e->users; ++u) n_act += e->sreq[u].used ? 1u : 0u;
        if (active_out != nullptr) *active_out = n_act;
        if (queued_out != nullptr) {
            std::lock_guard<std::mutex> lk(e->mu);
            *queued_out = uint32_t(e->pending.size());
        }
    } catch (const std::exception &x) {
        e->eng.on_prefill_chunk = nullptr;
        e->eng.on_interleave = nullptr;
        return fatal_error(e, err, err_len, "step", &x);
    } catch (...) {
        e->eng.on_prefill_chunk = nullptr;
        e->eng.on_interleave = nullptr;
        return fatal_error(e, err, err_len, "step", nullptr);
    }
    return STRATA_LAB_OK;
}

} // extern "C"

extern "C" {

int strata_lab_get_prefix_stats(const strata_lab *e, strata_lab_prefix_stats *out) {
    if (e == nullptr || out == nullptr || out->struct_size < sizeof(strata_lab_prefix_stats)) return STRATA_LAB_EINVAL;
    strata_lab_prefix_stats r{};
    r.struct_size = sizeof(strata_lab_prefix_stats);
    if (e->ds) {                                                      // Q-D D4c: DeepSeek host-RAM + SSD prefix cache
        e->ds->get_prefix_stats(*out);
        return STRATA_LAB_OK;
    }
    const auto &pc = e->eng.prefix_cache();
    r.gddr_slots = uint32_t(pc.num_slots());
    r.gddr_used = uint32_t(pc.used_entries());
    r.gddr_free_pages = uint32_t(pc.free_kv_pages());
    r.gddr_evictions = pc.evictions();
    const auto hs = e->eng.prefix_host_stats();
    r.ram_cap_bytes = e->eng.prefix_host_capacity();
    r.ram_bytes = hs.bytes;
    r.ram_entries = hs.entries;
    r.spills = hs.spills;
    r.spill_bytes = hs.spill_bytes;
    r.restores = hs.restores;
    r.restore_bytes = hs.restore_bytes;
    r.dropped = hs.dropped;
    r.too_short = hs.too_short;
    r.spill_ms = hs.spill_ms;
    r.restore_ms = hs.restore_ms;
    const auto ds = e->eng.prefix_ssd_stats();
    r.ssd_cap_bytes = e->eng.prefix_ssd_capacity();
    r.ssd_bytes = ds.bytes;
    r.ssd_entries = ds.entries;
    r.ssd_stored = ds.stored;
    r.ssd_loaded = ds.loaded;
    r.ssd_dropped = ds.dropped;
    r.ssd_failed = ds.failed;
    r.ssd_store_ms = ds.store_ms;
    r.ssd_load_ms = ds.load_ms;
    *out = r;
    return STRATA_LAB_OK;
}

int strata_lab_save_session(strata_lab *e, const char *path, uint64_t min_free_bytes, uint32_t *tokens_out, uint64_t *bytes_out,
                            double *ms_out, int *published_out, char *err, size_t err_len) {
    if (published_out) *published_out = 0;
    if (e == nullptr || path == nullptr || *path == '\0') return fail(STRATA_LAB_EINVAL, err, err_len, "engine or path missing");
    if (e->fatal) return fail(STRATA_LAB_ESTATE, err, err_len, "the engine failed earlier: close it");
    if (e->ds) {                                                      // Q-D D4c: DeepSeek session file
        if (e->users != 1u || e->mode.load() == kModeMulti || e->ds->one_user_busy())
            return fail(STRATA_LAB_ESTATE, err, err_len, "session files are for a one-user engine between requests");
        std::string msg;
        int rc = STRATA_LAB_EIO;
        try {
            rc = e->ds->save_session(path, min_free_bytes, tokens_out, bytes_out, ms_out, published_out, msg);
        } catch (const std::exception &x) {
            return fatal_error(e, err, err_len, "save", &x);
        } catch (...) {
            return fatal_error(e, err, err_len, "save", nullptr);
        }
        return rc == STRATA_LAB_OK ? STRATA_LAB_OK : fail(rc, err, err_len, msg);
    }
    if (e->users != 1u || e->mode.load() == kModeMulti || e->active)
        return fail(STRATA_LAB_ESTATE, err, err_len, "session files are for a one-user engine between requests");
    const auto t0 = Clock::now();
    std::vector<q38srv::PrefixHostTier::HEntry> hs;
    try {
        hs = e->eng.export_session(e->last_conv, e->last_prompt_len);
        if (hs.empty()) return fail(STRATA_LAB_EINVAL, err, err_len, "no conversation to save (the prefix cache is off or empty)");
    } catch (const std::exception &x) {
        return fatal_error(e, err, err_len, "save: reading the prefix cache", &x);
    }
    uint64_t all_bytes = 0u;
    std::vector<const q38srv::PrefixHostTier::HEntry *> ptrs;
    for (const auto &x : hs) {
        all_bytes += x.bytes;
        ptrs.push_back(&x);
    }
    const q38srv::PrefixHostTier::HEntry &h = hs.front(); // the conversation's end state
    const std::filesystem::path p(path);
    const std::filesystem::path dir = p.has_parent_path() ? p.parent_path() : std::filesystem::path(".");
    struct statvfs vs{};
    if (::statvfs(dir.c_str(), &vs) != 0) return fail(STRATA_LAB_EIO, err, err_len, "save: cannot stat " + dir.string());
    const uint64_t avail = uint64_t(vs.f_bavail) * uint64_t(vs.f_frsize);
    const uint64_t need = all_bytes + (64ull << 20) + min_free_bytes;
    if (avail < need)
        return fail(STRATA_LAB_ESTORAGE, err, err_len,
                    "save: " + std::to_string(avail >> 20) + " MiB free, the file needs " + std::to_string((all_bytes >> 20) + 64u) +
                        " MiB plus " + std::to_string(min_free_bytes >> 20) + " MiB kept free");
    const std::string tmp = std::string(path) + ".tmp-" + std::to_string(::getpid());
    uint64_t bytes = 0u;
    try {
        bytes = q38srv::write_prefix_entries(tmp, e->eng.prefix_file_fp(), ptrs);
    } catch (const std::exception &x) {
        ::unlink(tmp.c_str());
        const bool full = std::strstr(x.what(), "No space left") != nullptr;
        return fail(full ? STRATA_LAB_ESTORAGE : STRATA_LAB_EIO, err, err_len, std::string("save: ") + x.what());
    }
    if (::rename(tmp.c_str(), path) != 0) {
        const std::string why = std::strerror(errno);
        ::unlink(tmp.c_str());
        return fail(STRATA_LAB_EIO, err, err_len, "save: rename: " + why);
    }
    if (published_out) *published_out = 1;
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    const bool synced = dfd >= 0 && ::fsync(dfd) == 0;
    if (dfd >= 0) ::close(dfd);
    if (!synced) return fail(STRATA_LAB_EIO, err, err_len, "save: the folder flush failed (the new file is in place)");
    if (tokens_out) *tokens_out = uint32_t(h.tokens.size());
    if (bytes_out) *bytes_out = bytes;
    if (ms_out) *ms_out = ms_since(t0);
    return STRATA_LAB_OK;
}

int strata_lab_restore_session(strata_lab *e, const char *path, uint32_t *tokens_out, uint64_t *bytes_out, double *ms_out, char *err,
                               size_t err_len) {
    if (e == nullptr || path == nullptr || *path == '\0') return fail(STRATA_LAB_EINVAL, err, err_len, "engine or path missing");
    if (e->fatal) return fail(STRATA_LAB_ESTATE, err, err_len, "the engine failed earlier: close it");
    if (e->ds) {                                                      // Q-D D4c: DeepSeek session file
        if (e->users != 1u || e->mode.load() == kModeMulti || e->ds->one_user_busy())
            return fail(STRATA_LAB_ESTATE, err, err_len, "session files are for a one-user engine between requests");
        std::string msg;
        int rc = STRATA_LAB_EIO;
        try {
            rc = e->ds->restore_session(path, tokens_out, bytes_out, ms_out, msg);
        } catch (const std::exception &x) {
            return fatal_error(e, err, err_len, "restore", &x);
        } catch (...) {
            return fatal_error(e, err, err_len, "restore", nullptr);
        }
        return rc == STRATA_LAB_OK ? STRATA_LAB_OK : fail(rc, err, err_len, msg);
    }
    if (e->users != 1u || e->mode.load() == kModeMulti || e->active)
        return fail(STRATA_LAB_ESTATE, err, err_len, "session files are for a one-user engine between requests");
    const auto t0 = Clock::now();
    std::vector<q38srv::PrefixHostTier::HEntry> hs;
    uint64_t bytes = 0u;
    try {
        hs = q38srv::read_prefix_entries(path, e->eng.prefix_file_fp(), &bytes);
    } catch (const std::bad_alloc &) {
        return fail(STRATA_LAB_EIO, err, err_len, "restore: not enough memory to read the file");
    } catch (const std::exception &x) {
        const std::string w = x.what();
        const bool foreign = w.find("fingerprint") != std::string::npos || w.find("not a prefix file") != std::string::npos ||
                             w.find("out of range") != std::string::npos;
        return fail(foreign ? STRATA_LAB_EINVAL : STRATA_LAB_EIO, err, err_len, "restore: " + w);
    }
    size_t longest = 0u;
    try {
        for (auto it = hs.rbegin(); it != hs.rend(); ++it) { // the turn checkpoint first, the end state (the file's first) last: newest
            if (!e->eng.import_prefix(*it))
                return fail(STRATA_LAB_EINVAL, err, err_len, "restore: the prefix cache is off or has no room for the session");
            longest = std::max(longest, it->tokens.size());
        }
    } catch (const std::exception &x) {
        return fatal_error(e, err, err_len, "restore: writing the prefix cache", &x);
    }
    if (tokens_out) *tokens_out = uint32_t(longest);
    if (bytes_out) *bytes_out = bytes;
    if (ms_out) *ms_out = ms_since(t0);
    return STRATA_LAB_OK;
}

int strata_lab_close(strata_lab *e, char *err, size_t err_len) {
    if (e == nullptr) return STRATA_LAB_OK;
    std::string msg;
    try {
        if (e->ds) {
            e->ds.reset();                                            // the DeepSeek engine's destructor unpins and closes
        } else {
            e->eng.on_prefill_chunk = nullptr;
            e->eng.shutdown();
        }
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
