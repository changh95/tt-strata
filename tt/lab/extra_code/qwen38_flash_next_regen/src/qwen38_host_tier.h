// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host-RAM expert tier policy, STRP v1 profile loader, budgeted placement planner, and Strata LFU-decay swap engine
// (Strata milestone Q-L B2).
// - Backbone layers (0..47) hold resident_slots + spares in GDDR6 and 100% of experts in pinned anonymous host RAM
//   (expert-major HostExpertLayout, 16,200 MiB/chip on TP4 <= 16 GiB single-pin cap).
// - MTP layer 48 stays 100% resident in GDDR6 (337.5 MiB/chip, identity, never tiered or swapped).
// - Between decode/verify rounds (and once after prefill settle), Chip 0 exports compact per-layer routing logs to
//   DRAM ch 0; HostExpertTier runs Strata's LFU-decay rule (adapt_every=4, decay=0.7, u>=2.0, gain>=1.5, max 96 swaps)
//   and drives ExpertSlotTable's 2-generation zero-race replace/publish protocol with 4-chip parallel BAR4 WC writes.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "qwen38_bm_fw.h"
#include "qwen38_expert_slots_host.h"
#include "tt_qb2_session.h"

namespace q38slots {

constexpr float kAdaptDecayDefault = 0.7f;
constexpr float kAdaptMinGainDefault = 1.5f;
constexpr float kAdaptMinCandDefault = 2.0f;

// Exact match for Strata's strata::program::adapt_decay_checked (include/strata/program/adapt_decay.hpp).
inline float adapt_decay_checked(double v) {
    if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
        return kAdaptDecayDefault;
    }
    return float(v);
}

struct HostTierOpts {
    uint32_t budget_pct = 100u;     // 1..100 (100 = all resident, host tier disabled)
    uint32_t spares = 0u;           // 0 = auto (4 when budget_pct < 100, else 0); explicit 0..64
    std::string profile_path;       // STRP v1 binary path (empty or "none" = no profile)
    uint32_t adapt_every = 4u;      // 0 = static residency (swaps disabled)
    uint32_t adapt_swaps = 96u;     // global max swaps per adapt cycle across all backbone layers
    float adapt_decay = kAdaptDecayDefault;
    float adapt_min_gain = kAdaptMinGainDefault;
    float adapt_min_cand = kAdaptMinCandDefault;
    bool verify_swaps = false;      // full byte-for-byte readback verify of every swapped slot
    bool p2p_pull_stress = false;   // opt-in B0 P2P+pull concurrency stress flag (TT_BM_FLAG_P2P_PULL_STRESS)

    bool enabled() const { return budget_pct < 100u; }
};

inline uint32_t parse_env_u32_range(const char *name, const char *val, uint32_t def_val, uint32_t lo, uint32_t hi) {
    if (!val || *val == '\0') {
        return def_val;
    }
    char *end = nullptr;
    const unsigned long n = std::strtoul(val, &end, 10);
    if (!end || *end != '\0' || n < lo || n > hi) {
        throw std::runtime_error(std::string(name) + ": '" + val + "' is not in " + std::to_string(lo) + ".." +
                                 std::to_string(hi));
    }
    return uint32_t(n);
}

inline HostTierOpts host_tier_opts_from_env() {
    HostTierOpts o;
    o.budget_pct = parse_env_u32_range("TT_Q38_EXPERT_BUDGET_PCT", std::getenv("TT_Q38_EXPERT_BUDGET_PCT"), 100u, 1u,
                                       100u);
    if (const char *sp = std::getenv("TT_Q38_EXPERT_SPARES"); sp && *sp != '\0') {
        o.spares = parse_env_u32_range("TT_Q38_EXPERT_SPARES", sp, 0u, 0u, 64u);
    }
    if (const char *pr = std::getenv("TT_Q38_EXPERT_PROFILE"); pr && *pr != '\0') {
        o.profile_path = pr;
    }
    o.adapt_every = parse_env_u32_range("TT_Q38_ADAPT_EVERY", std::getenv("TT_Q38_ADAPT_EVERY"), 4u, 0u, 1024u);
    o.adapt_swaps = parse_env_u32_range("TT_Q38_ADAPT_SWAPS", std::getenv("TT_Q38_ADAPT_SWAPS"), 96u, 0u, 512u);
    if (const char *dc = std::getenv("TT_Q38_ADAPT_DECAY"); dc && *dc != '\0') {
        char *end = nullptr;
        const double v = std::strtod(dc, &end);
        o.adapt_decay = (end && *end == '\0') ? adapt_decay_checked(v) : kAdaptDecayDefault;
    }
    if (const char *mg = std::getenv("TT_Q38_ADAPT_MIN_GAIN"); mg && *mg != '\0') {
        char *end = nullptr;
        const double v = std::strtod(mg, &end);
        if (!end || *end != '\0' || !std::isfinite(v) || v < 0.0) {
            throw std::runtime_error(std::string("TT_Q38_ADAPT_MIN_GAIN: bad value '") + mg + "'");
        }
        o.adapt_min_gain = float(v);
    }
    if (const char *vs = std::getenv("TT_Q38_VERIFY_SWAPS"); vs && *vs != '\0') {
        o.verify_swaps = (std::atoi(vs) != 0);
    }
    if (const char *ps = std::getenv("TT_Q38_P2P_PULL_STRESS"); ps && *ps != '\0') {
        o.p2p_pull_stress = (std::atoi(ps) != 0);
#if !TT_BM_WITH_PULL_STRESS
        if (o.p2p_pull_stress) {
            throw std::runtime_error("TT_Q38_P2P_PULL_STRESS: this build's batch_mtp image has no pull-stress helper "
                                     "(Q-L B3 code room); rebuild tt-lab with make.py --env TT_BM_PULL_STRESS=1");
        }
#endif
    }
    return o;
}

// Exact binary reader for Strata STRP v1 profiles (src/core/expert_cache.cpp:read_expert_profile).
// Format: "STRP" (4 B) + uint32_t[5]{version=1, n_layers, n_expert, slots, n_ranked} + n_ranked * uint16_t[2]{layer, e}.
inline bool read_strp_v1(const std::string &path, uint32_t n_layers, uint32_t n_experts,
                         std::vector<std::pair<uint32_t, uint32_t>> &ranked, uint32_t &slots_out, std::string &err) {
    ranked.clear();
    slots_out = 0u;
    std::FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "read_strp_v1: cannot open " + path;
        return false;
    }
    char magic[4] = {};
    uint32_t hdr[5] = {};
    if (std::fread(magic, 1, 4, f) != 4u || std::fread(hdr, 4, 5, f) != 5u) {
        std::fclose(f);
        err = "read_strp_v1: " + path + " is too short to hold a header";
        return false;
    }
    if (std::memcmp(magic, "STRP", 4) != 0) {
        std::fclose(f);
        err = "read_strp_v1: " + path + " does not start with STRP";
        return false;
    }
    const uint32_t version = hdr[0], nl = hdr[1], ne = hdr[2], want = hdr[3], n_ranked = hdr[4];
    if (version != 1u) {
        std::fclose(f);
        err = "read_strp_v1: " + path + " is version " + std::to_string(version) + ", expected 1";
        return false;
    }
    if (nl != n_layers || ne != n_experts) {
        std::fclose(f);
        err = "read_strp_v1: " + path + " is " + std::to_string(nl) + "x" + std::to_string(ne) + ", expected " +
              std::to_string(n_layers) + "x" + std::to_string(n_experts);
        return false;
    }
    if (want > uint64_t(n_layers) * uint64_t(n_experts) || n_ranked > want) {
        std::fclose(f);
        err = "read_strp_v1: header slots/n_ranked out of range";
        return false;
    }
    std::vector<uint16_t> raw(size_t(n_ranked) * 2u);
    if (n_ranked > 0u && std::fread(raw.data(), 2, raw.size(), f) != raw.size()) {
        std::fclose(f);
        err = "read_strp_v1: ranked list is truncated";
        return false;
    }
    std::fclose(f);
    ranked.resize(n_ranked);
    for (uint32_t i = 0u; i < n_ranked; ++i) {
        const uint32_t l = raw[size_t(i) * 2u];
        const uint32_t e = raw[size_t(i) * 2u + 1u];
        if (l >= n_layers || e >= n_experts) {
            err = "read_strp_v1: pair " + std::to_string(i) + " (" + std::to_string(l) + ", " + std::to_string(e) +
                  ") out of range";
            ranked.clear();
            return false;
        }
        ranked[i] = {l, e};
    }
    slots_out = want;
    return true;
}

struct BudgetedPlan {
    bool host_tier = false;
    uint32_t budget_pct = 100u;
    uint32_t backbone_layers = 48u;
    uint32_t total_layers = 49u;
    uint32_t n_experts = TT_Q38_NUM_EXPERTS;      // the backbone layers' expert count (one for all of them)
    uint32_t resident_slots = TT_Q38_NUM_EXPERTS; // per backbone layer
    uint32_t spares = 0u;                         // per backbone layer
    bool used_profile = false;
    std::vector<uint32_t> layer_experts;          // size total_layers (Q-L B1b: per-layer expert count)
    std::vector<uint32_t> n_slots;                // size total_layers
    std::vector<LayerSlots> layers;               // size total_layers
};

// Build load-time resident placement + slot table for all layers (backbone 0..backbone_layers-1 budgeted;
// MTP layer >= backbone_layers always 100% resident in GDDR6). `layer_experts[l]` is layer l's expert count (Q-L B1b); a
// budgeted host tier needs one count for every backbone layer (the host arena is expert-major with one layer stride).
inline BudgetedPlan build_budgeted_plan(const HostTierOpts &opts, const SlotLayoutOpts &slot_opts,
                                        uint32_t total_layers, uint32_t backbone_layers,
                                        const std::vector<uint32_t> &layer_experts) {
    if (opts.budget_pct < 1u || opts.budget_pct > 100u) {
        throw std::runtime_error("build_budgeted_plan: budget_pct must be in 1..100");
    }
    if (backbone_layers > total_layers || total_layers == 0u || layer_experts.size() != total_layers) {
        throw std::runtime_error("build_budgeted_plan: bad layer/expert counts");
    }
    for (uint32_t e : layer_experts) {
        if (e == 0u || e > TT_Q38_SLOT_ROW_ENTRIES) {
            throw std::runtime_error("build_budgeted_plan: bad layer/expert counts");
        }
    }
    const uint32_t n_experts = layer_experts[0];
    if (opts.budget_pct < 100u && slot_opts.mode == SlotMode::off) {
        throw std::runtime_error("build_budgeted_plan: budgeted host tier requires slot tables (TT_Q38_EXPERT_LAYOUT != off)");
    }
    if (opts.budget_pct < 100u && slot_opts.mode == SlotMode::table_only) {
        throw std::runtime_error("build_budgeted_plan: table-only mode is incompatible with budget_pct < 100");
    }

    BudgetedPlan plan{};
    plan.host_tier = (opts.budget_pct < 100u);
    plan.budget_pct = opts.budget_pct;
    plan.backbone_layers = backbone_layers;
    plan.total_layers = total_layers;
    plan.n_experts = n_experts;
    plan.layer_experts = layer_experts;
    plan.n_slots.resize(total_layers);
    plan.layers.resize(total_layers);

    if (!plan.host_tier) {
        plan.resident_slots = n_experts;
        plan.spares = slot_opts.spares;
        for (uint32_t l = 0u; l < total_layers; ++l) {
            plan.n_slots[l] = layer_experts[l] + slot_opts.spares;
            plan.layers[l] = layer_slots(slot_opts, l, layer_experts[l]);
        }
        return plan;
    }
    for (uint32_t l = 0u; l < backbone_layers; ++l) {
        if (layer_experts[l] != n_experts) {
            throw std::runtime_error("build_budgeted_plan: the host tier needs one expert count for every backbone layer (layer " +
                                     std::to_string(l) + " has " + std::to_string(layer_experts[l]) + ", layer 0 has " +
                                     std::to_string(n_experts) + ")");
        }
    }
    if (n_experts < 2u) {
        throw std::runtime_error("build_budgeted_plan: a budgeted host tier needs at least 2 experts a layer");
    }

    const long rounded = std::lround(double(n_experts) * double(opts.budget_pct) / 100.0);
    plan.resident_slots = uint32_t(std::clamp<long>(rounded, 1L, long(n_experts - 1u)));
    const uint32_t req_spares = (opts.spares > 0u) ? opts.spares : ((slot_opts.spares > 0u) ? slot_opts.spares : 4u);
    plan.spares = std::min<uint32_t>(req_spares, 64u);
    const uint32_t bb_slots = plan.resident_slots + plan.spares;

    // Select the resident_slots hot experts per backbone layer (STRP v1 order, then ascending fallback).
    std::vector<std::vector<uint32_t>> hot_e(backbone_layers);
    std::vector<std::vector<uint8_t>> chosen(backbone_layers, std::vector<uint8_t>(n_experts, 0u));
    if (!opts.profile_path.empty() && opts.profile_path != "none") {
        std::vector<std::pair<uint32_t, uint32_t>> ranked;
        uint32_t prof_slots = 0u;
        std::string err;
        if (!read_strp_v1(opts.profile_path, backbone_layers, n_experts, ranked, prof_slots, err)) {
            throw std::runtime_error(err);
        }
        plan.used_profile = true;
        for (const auto &[l, e] : ranked) {
            if (hot_e[l].size() < plan.resident_slots && !chosen[l][e]) {
                chosen[l][e] = 1u;
                hot_e[l].push_back(e);
            }
        }
    }
    for (uint32_t l = 0u; l < backbone_layers; ++l) {
        for (uint32_t e = 0u; e < n_experts && hot_e[l].size() < plan.resident_slots; ++e) {
            if (!chosen[l][e]) {
                chosen[l][e] = 1u;
                hot_e[l].push_back(e);
            }
        }
        plan.n_slots[l] = bb_slots;
        LayerSlots ls;
        ls.table.assign(n_experts, uint16_t(TT_Q38_SLOT_MISS));
        if (slot_opts.mode == SlotMode::permuted) {
            const std::vector<uint16_t> perm = seeded_slot_map(slot_opts.seed, l, plan.resident_slots, bb_slots);
            for (uint32_t i = 0u; i < plan.resident_slots; ++i) {
                ls.table[hot_e[l][i]] = perm[i];
            }
        } else {
            for (uint32_t i = 0u; i < plan.resident_slots; ++i) {
                ls.table[hot_e[l][i]] = uint16_t(i);
            }
        }
        ls.placement = ls.table;
        plan.layers[l] = std::move(ls);
    }

    // MTP layers (>= backbone_layers): always 100% resident in GDDR6 (0 misses, 0 spares).
    SlotLayoutOpts mtp_opts = slot_opts;
    mtp_opts.spares = 0u;
    for (uint32_t l = backbone_layers; l < total_layers; ++l) {
        plan.n_slots[l] = layer_experts[l];
        plan.layers[l] = layer_slots(mtp_opts, l, layer_experts[l]);
    }
    return plan;
}

// One expert count for every layer (the 512-expert Qwen pack, and the unit tests).
inline BudgetedPlan build_budgeted_plan(const HostTierOpts &opts, const SlotLayoutOpts &slot_opts,
                                        uint32_t total_layers, uint32_t backbone_layers, uint32_t n_experts) {
    return build_budgeted_plan(opts, slot_opts, total_layers, backbone_layers,
                               std::vector<uint32_t>(total_layers, n_experts));
}

struct HostTierStats {
    uint32_t budget_pct = 100u;
    uint32_t resident_slots = TT_Q38_NUM_EXPERTS;
    uint32_t spares = 0u;
    uint64_t host_arena_bytes_total = 0u;
    uint64_t picks_hit = 0u;
    uint64_t picks_miss = 0u;
    uint64_t unique_hit = 0u;
    uint64_t unique_miss = 0u;
    uint64_t swaps_total = 0u;
    uint64_t adapt_cycles = 0u;
    uint64_t verify_checks = 0u;
    double swap_ms_total = 0.0;

    double hit_rate() const {
        const uint64_t tot = picks_hit + picks_miss;
        return tot ? double(picks_hit) / double(tot) : 1.0;
    }
    double unique_hit_rate() const {
        const uint64_t tot = unique_hit + unique_miss;
        return tot ? double(unique_hit) / double(tot) : 1.0;
    }
};

struct ExpertSwap {
    float gain = 0.0f;
    uint32_t layer = 0u;
    uint32_t in_e = 0u;
    uint32_t out_e = 0u;
    int32_t dst_slot = -1;
};

struct LayerDramAddrs {
    uint32_t gu_addr = 0u;
    uint32_t half_addr = 0u;
    uint32_t dn_addr = 0u;
};

// Strata LFU-decay adaptive expert swap controller + persistent 4-chip BAR4 WC swap worker pool.
class HostExpertTier {
public:
    HostExpertTier() = default;
    ~HostExpertTier() { stop_workers(); }
    HostExpertTier(const HostExpertTier &) = delete;
    HostExpertTier &operator=(const HostExpertTier &) = delete;

    void init(const HostTierOpts &opts, uint32_t backbone_layers, uint32_t n_experts, uint32_t resident_slots,
              uint32_t spares, uint64_t host_arena_bytes_total) {
        opts_ = opts;
        opts_.adapt_decay = adapt_decay_checked(double(opts_.adapt_decay));
        L_ = backbone_layers;
        E_ = n_experts;
        usage_.assign(size_t(L_) * E_, 0.0f);
        heat_.assign(size_t(L_) * E_, 0.0);
        dram_dirty_[0].assign(L_, 0u);
        dram_dirty_[1].assign(L_, 0u);
        round_ctr_ = 0u;
        stats_ = HostTierStats{};
        stats_.budget_pct = opts_.budget_pct;
        stats_.resident_slots = resident_slots;
        stats_.spares = spares;
        stats_.host_arena_bytes_total = host_arena_bytes_total;
    }

    const HostTierOpts &opts() const { return opts_; }
    const HostTierStats &stats() const { return stats_; }
    const std::vector<float> &usage() const { return usage_; }
    const std::vector<double> &heat() const { return heat_; }
    uint32_t round_ctr() const { return round_ctr_; }

    void reset_stats() {
        stats_.picks_hit = 0u;
        stats_.picks_miss = 0u;
        stats_.unique_hit = 0u;
        stats_.unique_miss = 0u;
        stats_.swaps_total = 0u;
        stats_.adapt_cycles = 0u;
        stats_.verify_checks = 0u;
        stats_.swap_ms_total = 0.0;
    }

    // Parse Chip 0's compact 48-layer MoeRouteLogLayer buffer (TT_Q38_RLOG_STRIDE_SMALL or LARGE).
    void record_route_log(const uint8_t *buf, uint32_t stride_bytes) {
        if (!buf || stride_bytes < 4u || L_ == 0u) return;
        const uint32_t max_entries = (stride_bytes - 4u) / 2u;
        for (uint32_t l = 0u; l < L_; ++l) {
            const auto *w = (const uint16_t *)(buf + size_t(l) * stride_bytes);
            const uint32_t nu = std::min<uint32_t>(w[0], max_entries);
            float *u = usage_.data() + size_t(l) * E_;
            for (uint32_t i = 0u; i < nu; ++i) {
                const uint16_t ent = w[2u + i];
                const uint32_t eid = q38_rlog_eid(ent);
                const bool miss = q38_rlog_miss(ent);
                const uint32_t cnt = q38_rlog_cnt(ent);
                if (eid < E_ && cnt > 0u) {
                    u[eid] += float(cnt);
                    if (miss) {
                        stats_.picks_miss += cnt;
                        stats_.unique_miss += 1u;
                    } else {
                        stats_.picks_hit += cnt;
                        stats_.unique_hit += 1u;
                    }
                }
            }
        }
    }

    // Ingest Chip 0's 48 x 512 prefill tot_cnt histogram (capped per expert so one prompt does not drown decode).
    void record_pf_hist(const uint16_t *hist, const ExpertSlotTable *slots = nullptr, uint32_t max_add_per_exp = 64u) {
        if (!hist || L_ == 0u) return;
        for (uint32_t l = 0u; l < L_; ++l) {
            const uint16_t *row_h = hist + size_t(l) * TT_Q38_SLOT_ROW_ENTRIES;
            float *u = usage_.data() + size_t(l) * E_;
            for (uint32_t e = 0u; e < E_; ++e) {
                const uint32_t c = row_h[e];
                if (c == 0u) continue;
                const uint32_t add = std::min<uint32_t>(c, max_add_per_exp);
                u[e] += float(add);
                if (slots) {
                    const bool miss = (slots->slot_of(l, e) < 0);
                    if (miss) {
                        stats_.picks_miss += c;
                        stats_.unique_miss += 1u;
                    } else {
                        stats_.picks_hit += c;
                        stats_.unique_hit += 1u;
                    }
                }
            }
        }
    }

    bool step_adapt_due() {
        if (opts_.adapt_every == 0u || opts_.adapt_swaps == 0u) return false;
        return (++round_ctr_ % opts_.adapt_every) == 0u;
    }

    // Exact Strata LFU-decay candidate/victim selection bounded by slots.free_slots(l) and opts_.adapt_swaps.
    std::vector<ExpertSwap> select_swaps(const ExpertSlotTable &slots) const {
        std::vector<ExpertSwap> swaps;
        if (opts_.adapt_swaps == 0u || L_ == 0u) return swaps;

        std::vector<std::pair<float, uint32_t>> cand, vict;
        cand.reserve(E_);
        vict.reserve(E_);

        auto cmp_cand = [](const std::pair<float, uint32_t> &a, const std::pair<float, uint32_t> &b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };
        auto cmp_vict = [](const std::pair<float, uint32_t> &a, const std::pair<float, uint32_t> &b) {
            return (a.first != b.first) ? (a.first < b.first) : (a.second > b.second);
        };

        for (uint32_t l = 0u; l < L_; ++l) {
            const uint32_t avail = slots.free_slots(l);
            if (avail == 0u) continue;
            cand.clear();
            vict.clear();
            const float *u = usage_.data() + size_t(l) * E_;
            for (uint32_t e = 0u; e < E_; ++e) {
                if (slots.slot_of(l, e) < 0) {
                    if (u[e] >= opts_.adapt_min_cand) cand.emplace_back(u[e], e);
                } else {
                    vict.emplace_back(u[e], e);
                }
            }
            if (cand.empty() || vict.empty()) continue;
            std::sort(cand.begin(), cand.end(), cmp_cand);
            const size_t nc = std::min({cand.size(), vict.size(), size_t(avail)});
            std::partial_sort(vict.begin(), vict.begin() + ptrdiff_t(nc), vict.end(), cmp_vict);
            for (size_t i = 0u; i < nc; ++i) {
                if (cand[i].first < vict[i].first + opts_.adapt_min_gain) break;
                swaps.push_back({cand[i].first - vict[i].first, l, cand[i].second, vict[i].second, -1});
            }
        }
        std::stable_sort(swaps.begin(), swaps.end(), [](const ExpertSwap &a, const ExpertSwap &b) {
            if (a.gain != b.gain) return a.gain > b.gain;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.in_e < b.in_e;
        });
        if (swaps.size() > opts_.adapt_swaps) {
            swaps.resize(opts_.adapt_swaps);
        }
        return swaps;
    }

    // Always called on every adapt cycle (even when swaps is empty), matching Strata generate.cpp:13312.
    void decay_usage() {
        const size_t n = usage_.size();
        for (size_t i = 0u; i < n; ++i) {
            heat_[i] += double(usage_[i]);
            usage_[i] *= opts_.adapt_decay;
        }
    }

    // Persistent worker pool (1 thread per chip) to execute 4-chip parallel BAR4 WC writes with zero thread-spawn jitter.
    void start_workers(size_t num_chips) {
        stop_workers();
        if (num_chips <= 1u) return;
        stop_flag_ = false;
        job_epoch_ = 0u;
        workers_.reserve(num_chips);
        for (size_t c = 0u; c < num_chips; ++c) {
            workers_.emplace_back([this, c]() { worker_loop(c); });
        }
    }

    void stop_workers() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_flag_ = true;
            ++job_epoch_;
        }
        cv_work_.notify_all();
        for (auto &t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    // Execute one full adapt cycle against live GDDR6 via TtQb2Session (or a mock session in unit tests):
    //   1. select_swaps(slots)
    //   2. If non-empty: stage -> replace -> 4-chip parallel BAR4 WC write + readback fence -> upload dirty rows to
    //      inactive generation + readback fence -> publish(first_seq) -> return new generation in new_gen_out.
    //   3. Always decay_usage().
    // Returns number of swaps published (0 if no swaps occurred; new_gen_out unchanged in that case).
    template <typename SessionT>
    uint32_t run_adapt_cycle(SessionT &sess, ExpertSlotTable &slots, const HostExpertLayout &hlay,
                             const std::vector<PinnedHostArena> &arenas, const std::vector<LayerDramAddrs> &layer_addrs,
                             uint32_t slot_tab_addr, uint32_t slot_gen_stride, uint32_t first_seq,
                             uint32_t &new_gen_out) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<ExpertSwap> swaps = select_swaps(slots);
        uint32_t published_swaps = 0u;

        if (!swaps.empty()) {
            slots.stage();
            std::vector<ExpertSwap> applied;
            applied.reserve(swaps.size());
            for (auto &sw : swaps) {
                const int32_t dst = slots.replace(sw.layer, sw.out_e, sw.in_e);
                if (dst >= 0) {
                    sw.dst_slot = dst;
                    applied.push_back(sw);
                }
            }
            if (!applied.empty()) {
                const std::vector<uint32_t> dirty = slots.staged_dirty_layers();
                const uint32_t prev_active = slots.active_gen();
                const uint32_t next_gen = prev_active ^ 1u;
                // CRITICAL 2-generation ping-pong sync: DRAM[next_gen] still lacks any rows modified in the PREVIOUS
                // cycle (which only updated DRAM[prev_active]). Upload the union of `dirty` and `dram_dirty_[next_gen]`!
                std::vector<uint32_t> to_upload;
                to_upload.reserve(L_);
                for (uint32_t l : dirty) {
                    if (l < L_) dram_dirty_[next_gen][l] = 1u;
                }
                for (uint32_t l = 0u; l < L_; ++l) {
                    if (dram_dirty_[next_gen][l] != 0u) to_upload.push_back(l);
                }
                const size_t nc = sess.num_chips();
                const uint64_t layer_stride = hlay.layer_bytes(E_);
                const uint64_t exp_stride = hlay.exp_stride();
                const uint32_t dn_ch_b = hlay.dn_ch_bytes();
                const bool verify_full = opts_.verify_swaps;
                uint64_t v_checks = 0u;

                auto chip_job = [&](size_t c) {
                    const uint8_t *base_va = arenas.at(c).va;
                    uint8_t fence_buf[64]{};
                    std::vector<uint8_t> vbuf;
                    if (verify_full) {
                        vbuf.resize(SlotLayout::kPairBytes);
                    }
                    // 1) Write every swapped expert's 8 channels into its freshly assigned spare slot.
                    for (const auto &sw : applied) {
                        const uint8_t *eb = base_va + uint64_t(sw.layer) * layer_stride + uint64_t(sw.in_e) * exp_stride;
                        const LayerDramAddrs &la = layer_addrs.at(sw.layer);
                        const uint64_t dst_s = uint64_t(uint32_t(sw.dst_slot));
                        for (uint32_t ch = 0u; ch < 8u; ++ch) {
                            const uint8_t *p_src = eb + hlay.pair_off(ch);
                            const uint8_t *h_src = eb + hlay.half_off(ch);
                            const uint8_t *d_src = eb + hlay.dn_ch_off(ch);
                            const uint64_t gu_off = uint64_t(la.gu_addr) + dst_s * SlotLayout::kPairBytes;
                            const uint64_t hf_off = uint64_t(la.half_addr) + dst_s * SlotLayout::kHalfBytes;
                            const uint64_t dn_off = uint64_t(la.dn_addr) + dst_s * dn_ch_b;
                            sess.write_dram(c, ch, gu_off, p_src, SlotLayout::kPairBytes);
                            sess.write_dram(c, ch, hf_off, h_src, SlotLayout::kHalfBytes);
                            sess.write_dram(c, ch, dn_off, d_src, dn_ch_b);
                            if (verify_full) {
                                sess.read_dram(c, ch, gu_off, vbuf.data(), SlotLayout::kPairBytes);
                                if (std::memcmp(vbuf.data(), p_src, SlotLayout::kPairBytes) != 0) {
                                    throw std::runtime_error("HostExpertTier: verify_swaps pair mismatch chip " +
                                                             std::to_string(c) + " L" + std::to_string(sw.layer));
                                }
                                sess.read_dram(c, ch, hf_off, vbuf.data(), SlotLayout::kHalfBytes);
                                if (std::memcmp(vbuf.data(), h_src, SlotLayout::kHalfBytes) != 0) {
                                    throw std::runtime_error("HostExpertTier: verify_swaps half mismatch chip " +
                                                             std::to_string(c) + " L" + std::to_string(sw.layer));
                                }
                                sess.read_dram(c, ch, dn_off, vbuf.data(), dn_ch_b);
                                if (std::memcmp(vbuf.data(), d_src, dn_ch_b) != 0) {
                                    throw std::runtime_error("HostExpertTier: verify_swaps dn mismatch chip " +
                                                             std::to_string(c) + " L" + std::to_string(sw.layer));
                                }
                            }
                        }
                    }
                    // Fence BAR4 WC posted writes across all 8 channels with a 64 B readback of the last swap.
                    if (!verify_full) {
                        const auto &last = applied.back();
                        const uint8_t *eb =
                            base_va + uint64_t(last.layer) * layer_stride + uint64_t(last.in_e) * exp_stride;
                        const LayerDramAddrs &la = layer_addrs.at(last.layer);
                        const uint64_t dn_tail = uint64_t(la.dn_addr) + uint64_t(uint32_t(last.dst_slot)) * dn_ch_b +
                                                 (dn_ch_b - 64u);
                        for (uint32_t ch = 0u; ch < 8u; ++ch) {
                            sess.read_dram(c, ch, dn_tail, fence_buf, 64u);
                            if (std::memcmp(fence_buf, eb + hlay.dn_ch_off(ch) + (dn_ch_b - 64u), 64u) != 0) {
                                throw std::runtime_error("HostExpertTier: BAR4 fence readback mismatch on chip " +
                                                         std::to_string(c) + " ch " + std::to_string(ch));
                            }
                        }
                    }
                    // 2) Upload all stale + newly dirty slot-table rows into DRAM[next_gen] on ch 0 and fence tail.
                    const uint64_t gen_base = uint64_t(slot_tab_addr) + uint64_t(next_gen) * slot_gen_stride;
                    for (uint32_t l : to_upload) {
                        sess.write_dram(c, 0u, gen_base + uint64_t(l) * TT_Q38_SLOT_ROW_BYTES, slots.row(next_gen, l),
                                        TT_Q38_SLOT_ROW_BYTES);
                    }
                    if (!to_upload.empty()) {
                        const uint32_t last_l = to_upload.back();
                        uint32_t tail = 0u;
                        const uint32_t want_tail =
                            *(const uint32_t *)((const uint8_t *)slots.row(next_gen, last_l) +
                                                (TT_Q38_SLOT_ROW_BYTES - 4u));
                        sess.read_dram(c, 0u,
                                       gen_base + uint64_t(last_l) * TT_Q38_SLOT_ROW_BYTES +
                                           (TT_Q38_SLOT_ROW_BYTES - 4u),
                                       &tail, 4u);
                        if (tail != want_tail) {
                            throw std::runtime_error("HostExpertTier: slot-table fence readback mismatch on chip " +
                                                     std::to_string(c));
                        }
                    }
                };

                run_parallel_chips(nc, chip_job);
                v_checks = verify_full ? uint64_t(applied.size()) * nc * 8u * 3u : uint64_t(nc) * 8u;
                new_gen_out = slots.publish(first_seq);
                // DRAM[next_gen] is now 100% synced; DRAM[prev_active] lags on this cycle's `dirty` layers.
                for (uint32_t l : to_upload) dram_dirty_[next_gen][l] = 0u;
                for (uint32_t l : dirty) {
                    if (l < L_) dram_dirty_[prev_active][l] = 1u;
                }
                published_swaps = uint32_t(applied.size());
                stats_.swaps_total += published_swaps;
                stats_.verify_checks += v_checks;
            } else {
                // Nothing applied: abort staged change set WITHOUT flipping active_gen!
                slots.discard_stage();
            }
        }

        decay_usage();
        ++stats_.adapt_cycles;
        stats_.swap_ms_total +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return published_swaps;
    }

private:
    void worker_loop(size_t chip_idx) {
        uint64_t seen = 0u;
        for (;;) {
            std::function<void(size_t)> fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return job_epoch_ != seen; });
                seen = job_epoch_;
                if (stop_flag_) return;
                fn = cur_fn_;
            }
            std::exception_ptr ex;
            try {
                fn(chip_idx);
            } catch (...) {
                ex = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (ex && !first_exc_) first_exc_ = ex;
                if (--remaining_ == 0u) cv_done_.notify_one();
            }
        }
    }

    void run_parallel_chips(size_t nc, const std::function<void(size_t)> &fn) {
        if (nc <= 1u || workers_.size() != nc) {
            for (size_t c = 0u; c < nc; ++c) fn(c);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = fn;
            first_exc_ = nullptr;
            remaining_ = nc;
            ++job_epoch_;
        }
        cv_work_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return remaining_ == 0u; });
        std::exception_ptr ex = first_exc_;
        cur_fn_ = nullptr;
        first_exc_ = nullptr;
        if (ex) std::rethrow_exception(ex);
    }

    HostTierOpts opts_{};
    uint32_t L_ = 0u, E_ = 0u;
    std::vector<float> usage_;
    std::vector<double> heat_;
    std::vector<uint8_t> dram_dirty_[2];
    uint32_t round_ctr_ = 0u;
    HostTierStats stats_{};

    std::mutex mu_;
    std::condition_variable cv_work_, cv_done_;
    std::vector<std::thread> workers_;
    std::function<void(size_t)> cur_fn_;
    std::exception_ptr first_exc_;
    size_t remaining_ = 0u;
    uint64_t job_epoch_ = 0u;
    bool stop_flag_ = false;
};

} // namespace q38slots
