// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Unified 480-Core Continuous-Batching Serving Engine (`UnifiedEngine`) for `tt-lab serve`:
// - Single-copy GDDR6 load sharing Track 1 (`brisc_qwen38_decode`), Track 2/4 (`brisc_qwen38_batch_mtp`),
//   Track 3 (`brisc_qwen38_prefill` + TRISC0/1/2), and 480c Vision Tower (`vision-bfp8.ttq`) strictly <= 31.0 GiB/chip.
// - Fast BAR0-multicast firmware switch (<= 41 ms), auto-sized CoW PagedPrefixCache + on-device OP_CACHE_COPY,
//   and exact Track 4 per-slot sampling + Leviathan/Chen lossless MTP rejection sampling.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "qwen38_bm_dev_util.h"
#include "qwen38_cpu_lane_pool.h"
#include "qwen38_hf_tok.h"
#include "qwen38_prefix_cache.h"
#include "qwen38_prefix_file.h"
#include "qwen38_prefix_host_tier.h"
#include "qwen38_serve.h"
#include "qwen38_serve_grammar.h"
#include "qwen38_serve_req.h"
#include "qwen38_serve_sampler.h"
#include "qwen38_unified_load.h"
#include "qwen38_unified_rt.h"
#include "qwen38_unified_vis.h"
#include "strata_ttq_readahead.h"

namespace q38srv {

struct ActiveSlot {
    bool active = false;
    uint32_t uslot = 0u;
    ParsedRequest req;
    std::string cid;
    std::vector<int32_t> full_tokens;
    std::vector<int32_t> gen_tokens;
    uint32_t pos = 0u;
    uint32_t prefill_end = 0u; // While pos < prefill_end, slot steps short prompt tokens in-band with active batch!
    int32_t cur_tok = 0;
    uint64_t ple_prev[2]{qwen38::kEosTokenId, qwen38::kEosTokenId};
    size_t cached_prefix_tokens = 0u;
    size_t reasoning_tokens = 0u;
    bool in_think = false;
    bool in_tool_call = false;
    std::string tool_buf;
    size_t tool_call_idx = 0u;
    bool mtp_hres_valid = false;
    uint32_t h_row = 0u;
    bool pending_prompt_save = false;
    bool pending_dec_load_state = false;
    bool pending_bm_load_state = false;
    bool has_handoff_hres = false;
    std::string pending_utf8;
    std::string stop_buf;
    std::string out_bytes;
    bool sse_hdr_sent = false;
    bool finished = false;
    bool client_disconnected = false;
    std::string finish_reason = "length";
    std::chrono::steady_clock::time_point first_tok_time{};
    bool has_first_tok = false;
    uint32_t decode_rounds = 0u;
    uint32_t drafts_offered = 0u;  // Strata (tt/lab/capi): MTP draft tokens offered (K a speculative round)
    uint32_t drafts_accepted = 0u; // Strata: of them, the verify's matched drafts
    q38gram::GrammarState grammar;
};

class UnifiedEngine {
  public:
    q38tok::HfBpeTokenizer tokenizer;

    void load(const ServeOpts &opts, const q38uni::FirmwareBlobs &blobs) {
        opts_ = opts;
        q38slots::HostTierOpts hto = q38slots::host_tier_opts_from_env();
        if (opts.expert_budget_pct > 0u) hto.budget_pct = opts.expert_budget_pct;
        if (opts.expert_spares > 0u) hto.spares = opts.expert_spares;
        if (opts.adapt_every == 0xFFFFFFFFu) hto.adapt_every = 0u;
        else if (opts.adapt_every > 0u) hto.adapt_every = opts.adapt_every;
        if (opts.adapt_swaps > 0u) hto.adapt_swaps = opts.adapt_swaps;
        if (!opts.expert_profile_path.empty()) hto.profile_path = opts.expert_profile_path;
        if (hto.p2p_pull_stress) opts_.bm_flags |= TT_BM_FLAG_P2P_PULL_STRESS;

        // tt-strata: for 100%-resident loads, stream the whole .ttq into page cache ahead of uploads. For budgeted
        // host-tier loads (which allocate 63.28 GiB MADV_HUGEPAGE anon RAM), drop any stale .ttq page cache upfront
        // and use bounded 1-layer sliding WILLNEED + per-layer DONTNEED to prevent THP compaction / systemd-oomd PSI.
        std::unique_ptr<q38uni::TtqReadAhead> ttq_ahead;
        const std::string ttq_path = opts.model_dir + "/model-bfp4e-bfp8d-mtp.ttq";
        if (!hto.enabled()) {
            ttq_ahead = std::make_unique<q38uni::TtqReadAhead>(ttq_path, &q38uni::g_load_abort);
        }
        TtqFile ttq(ttq_path.c_str());
        if (hto.enabled()) {
            ttq.drop_cache();
        }
        tokenizer.load(opts.model_dir + "/tokenizer.json");
        fast_ple_.open_table(opts.model_dir + "/ple-table.bin", 16u);

        const std::string vis_path = opts.model_dir + "/vision-bfp8.ttq";
        const bool vis_exists = std::filesystem::exists(vis_path);
        bool want_vis = false;
        if (opts.vision_mode == VisionMode::force_on) {
            if (!vis_exists) throw std::runtime_error("--vision requested but missing " + vis_path);
            want_vis = true;
        } else if (opts.vision_mode == VisionMode::auto_load) {
            want_vis = vis_exists;
        }

        const auto t0 = std::chrono::steady_clock::now();
        rt_.open(opts.backend, opts.sim_path, 4u, blobs);
        rt_.set_extra_flags(opts_.bm_flags, opts_.dec_flags);

        q38uni::UnifiedLoadConfig cfg{};
        cfg.max_users = opts.max_users;
        cfg.max_seq_len = opts.max_seq_len;
        cfg.mtp_k = opts.mtp_k;
        cfg.chunk_size = 4096u;
        cfg.router_wfmt = opts.router_wfmt;
        cfg.sh_wfmt = opts.sh_wfmt;
        cfg.kv_bfp4 = opts.kv_bfp4;
        cfg.prefix_cache_slots = opts.prefix_cache_slots;
        cfg.reserve_vision_mb = want_vis ? 140u : 0u;
        cfg.expert_slots = q38slots::slot_layout_from_env(); // TT_Q38_EXPERT_LAYOUT, TT_Q38_EXPERT_SPARES
        cfg.host_tier = hto;
        cfg.cpu_lane = q38lane::opts_from_env(); // Q-L B3: TT_Q38_CPU_LANE, _CPU, _FORCE, _DRAM
        if (cfg.cpu_lane.enabled && !cfg.cpu_lane.cpu_from_env) {
            // Q-L B3 (owner 2026-12-11): CPU experts a layer by host-tier budget, from queue277 / 281 / 282: >= 75% -> 0 (the lane
            // ties or loses), 50-74% -> 2 (+9-21%, Ref A' 9), < 50% -> 1 (+11-14%, Ref A' 11; 2 gave Ref A' 19 at 38%).
            const uint32_t b = hto.budget_pct;
            cfg.cpu_lane.cpu_per_layer = (b >= 75u) ? 0u : ((b >= 50u) ? 2u : 1u);
            if (cfg.cpu_lane.cpu_per_layer == 0u && cfg.cpu_lane.force.empty()) cfg.cpu_lane.enabled = false;
            std::printf("[serve] CPU lane: %u CPU expert(s) a layer at a %u%% expert budget%s\n", cfg.cpu_lane.cpu_per_layer, b,
                        cfg.cpu_lane.enabled ? "" : " (lane off)");
            std::fflush(stdout);
        }
        // Q-L B3 H2: the ExpertPool compute over the pack's GGUF experts (TT_Q38_CPU_LANE_PACK=<dir>:<tier>), registered before
        // the engine pins its threads (the pool reads the caller's allowed CPUs when it is built).
        if (cfg.cpu_lane.enabled && !q38lane::compute_slot()) {
            std::printf("[serve] CPU lane pool: %s\n", q38lane::register_pool_compute(q38lane::pool_opts_from_env()).c_str());
        }
        if (cfg.cpu_lane.enabled && !q38lane::compute_slot()) {
            throw std::runtime_error("TT_Q38_CPU_LANE=1 needs a registered CPU-lane compute (q38lane::compute_slot())");
        }
        // Q-L B1b: TT_Q38_TOP_K_OVERRIDE = 1..10 routes every layer to that top-k (e.g. a K = 8 device smoke on the top-10 .ttq);
        // unset = the .ttq header's top-k.
        cfg.top_k_override = q38slots::parse_env_u32_range("TT_Q38_TOP_K_OVERRIDE", std::getenv("TT_Q38_TOP_K_OVERRIDE"), 0u,
                                                           1u, TT_Q38_MAX_TOP_K);

        q38uni::load_unified_model(rt_, ttq, cfg, md_);
        if (md_.lane_opts.enabled && q38lane::registered_pool() != nullptr) {
            for (uint32_t l = 0u; l < TT_Q38_LAYERS; ++l) {
                if (q38lane::registered_pool()->n_experts(l) != md_.backbone_experts) {
                    throw std::runtime_error("CPU lane: the GGUF pack (TT_Q38_CPU_LANE_PACK) has " +
                                             std::to_string(q38lane::registered_pool()->n_experts(l)) + " experts in layer " +
                                             std::to_string(l) + ", the .ttq " + std::to_string(md_.backbone_experts) +
                                             ": not the pack this .ttq was converted from");
                }
            }
        }
        if (md_.lane_opts.enabled) {
            rt_.enable_cpu_lane(md_.lane_rec_dram_addr, md_.lane_host.pinned ? md_.lane_host.va : nullptr,
                                q38lane::compute_slot());
            opts_.bm_flags |= TT_BM_FLAG_CPU_LANE;
            rt_.set_extra_flags(opts_.bm_flags, opts_.dec_flags);
        }
        host_tier_.init(md_.host_tier_opts, TT_Q38_LAYERS, md_.backbone_experts, md_.resident_slots, md_.backbone_spares,
                        md_.host_arena_bytes_total);
        if (md_.host_tier_opts.enabled()) {
            host_tier_.start_workers(rt_.num_chips());
            rlog_buf_.assign(TT_Q38_RLOG_TOTAL_BYTES, 0u);
            pf_hist_buf_.assign(size_t(TT_Q38_RLOG_LAYERS) * TT_Q38_SLOT_ROW_ENTRIES, 0u);
        }
        ttq_ahead_s_ = (ttq_ahead && ttq_ahead->finished()) ? ttq_ahead->seconds() : -1.0;
        if (want_vis) {
            vis_.load(rt_, vis_path);
            md_.budget.vision_mb = vis_.dram_mb;
            md_.budget.total_mb = rt_.dram_used_mb();
        }
        pcache_.init(md_.pool.num_snap_slots, md_.pool.num_kv_pages);
        // tt-strata Q-L C2-1: the host-RAM tier, when asked for and the GDDR6 cache is on.
        if (opts.prefix_ram_bytes > 0u) { // the RAM tier must fit in what the host has free now, with room for everything else
            const uint64_t avail = TtQb2Session::mem_available_kib() * 1024ull;
            if (opts.prefix_ram_bytes > avail / 2u)
                throw std::runtime_error("prefix RAM tier of " + std::to_string(opts.prefix_ram_bytes >> 20) + " MiB is more than half of the " +
                                         std::to_string(avail >> 20) + " MiB the host has available");
        }
        ptier_.init((opts.prefix_ram_bytes > 0u && pcache_.enabled()) ? opts.prefix_ram_bytes : 0u, opts.prefix_spill_min,
                    opts.prefix_restore_min);
        ptier_.set_parallel(rt_.is_silicon());
        ppl_ = PrefixPoolLayout{md_.pool.pool_gdn_state, md_.pool.pool_gdn_conv, md_.pool.pool_qsa_tail, md_.pool.pool_ple_hist,
                                md_.pool.pool_hres, md_.pool.pool_kv_pages, md_.pool.pool_ik_pages, md_.pool.gdn_layer_cnt,
                                md_.pool.qsa_layer_cnt, md_.pool.kv_blk_bytes};
        {
            std::error_code ec;
            const auto ttq_bytes = std::filesystem::file_size(std::filesystem::path(opts.model_dir) / "model-bfp4e-bfp8d-mtp.ttq", ec);
            prefix_model_id_ = std::filesystem::path(opts.model_dir).filename().string() + "|" + std::to_string(ec ? 0u : ttq_bytes) +
                               "|mtp" + std::to_string(opts.mtp_k > 0u ? 1 : 0);
        }
        if (opts.prefix_ssd_bytes > 0u && ptier_.enabled()) { // tt-strata Q-L C2-2: the SSD tier under the RAM tier
            pssd_.init(opts.prefix_ssd_dir, opts.prefix_ssd_bytes, prefix_file_fingerprint(ppl_, rt_.num_chips(), prefix_model_id_));
            ptier_.overflow = [this](PrefixHostTier::HEntry &&h) {
                const size_t n = h.tokens.size();
                const auto before = pssd_.stats();
                pssd_.store(std::move(h));
                const auto after = pssd_.stats();
                if (after.stored > before.stored)
                    std::printf("[serve] prefix SSD tier: stored %zu tokens (%.1f MiB) in %.1f ms; SSD tier %llu entries, %.1f MiB\n", n,
                                double(after.stored_bytes - before.stored_bytes) / 1048576.0, after.store_ms - before.store_ms,
                                (unsigned long long)after.entries, double(after.bytes) / 1048576.0);
                else
                    std::printf("[serve] prefix SSD tier: %zu tokens not stored (dropped %llu, failed %llu)\n", n,
                                (unsigned long long)after.dropped, (unsigned long long)after.failed);
                std::fflush(stdout);
            };
        }
        pcache_.set_record_evictions(ptier_.enabled());
        samp_.init(rt_, md_, opts.max_users);
        gram_.init(tokenizer, rt_, md_);
        slots_.resize(opts.max_users);
        for (uint32_t u = 0u; u < opts.max_users; ++u) slots_[u].uslot = u;
        ple_flat_.resize(size_t(TT_BM_MAX_ROWS) * TT_Q38_DIM, 0u);
        for (uint32_t bi = 0u; bi < 2u; ++bi)
            for (size_t c = 0; c < rt_.num_chips(); ++c)
                for (uint32_t ch = 0u; ch < 8u; ++ch)
                    pf_ple_cbs_[bi][c][ch].assign(2u * 40u * TT_MM_BF16_BLOCK_BYTES, 0u);

        // Pre-boot batch_mtp (or decode when --users 1 --mtp 0) so first warm/short request has 0 switch cost!
        rt_.switch_image((opts.max_users == 1u && opts.mtp_k == 0u) ? q38uni::ActiveImage::decode
                                                                   : q38uni::ActiveImage::batch_mtp);

        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[serve] Unified 480c load in %.2f s | users=%u context=%u mtp=%u vision=%s | "
                    "DRAM: %u MiB/chip (%.2f GiB <= 31.0 GiB) "
                    "[wt+slots=%u sc=%u vis=%u pfx_gdn=%u(%u slots) pfx_kv=%u(%u pages = %uk tok)]\n",
                    sec, opts.max_users, opts.max_seq_len, opts.mtp_k, vis_.loaded ? "on" : "off", md_.budget.total_mb,
                    double(md_.budget.total_mb) / 1024.0, md_.budget.weights_and_slots_mb, md_.budget.pf_scratch_mb,
                    md_.budget.vision_mb, md_.budget.prefix_gdn_mb, md_.budget.snap_slots, md_.budget.prefix_kv_mb,
                    md_.budget.kv_pages, uint32_t((size_t(md_.budget.kv_pages) * PagedPrefixCache::kPageTokens) / 1024u));
        std::printf("[serve] Prefill DVFS: %s (p300=%s, decode=1350 MHz)\n",
                    (rt_.prefill_aiclk_mhz() > 0u) ? (std::to_string(rt_.prefill_aiclk_mhz()) + " MHz").c_str()
                                                   : "uncapped",
                    rt_.session().is_p300_card() ? "yes" : "no");
        std::fflush(stdout);
    }

    void shutdown() {
        host_tier_.stop_workers();
        if (md_.host_tier_opts.enabled()) {
            const auto &st = host_tier_.stats();
            std::printf("[serve] Host tier summary: budget=%u%% hit_rate=%.2f%% (picks %llu/%llu, unique %.2f%%) "
                        "swaps=%llu cycles=%llu swap_ms=%.1f verify=%llu\n",
                        st.budget_pct, 100.0 * st.hit_rate(), (unsigned long long)st.picks_hit,
                        (unsigned long long)(st.picks_hit + st.picks_miss), 100.0 * st.unique_hit_rate(),
                        (unsigned long long)st.swaps_total, (unsigned long long)st.adapt_cycles, st.swap_ms_total,
                        (unsigned long long)st.verify_checks);
            std::fflush(stdout);
        }
        if (rt_.p2p_cmds() > 0u) {
            const double p2p_ms = (double(rt_.p2p_cycles_sum()) / double(rt_.p2p_cmds())) / 1350000.0;
            std::printf("[serve] B0 P2P timing: cmds=%llu avg_p2p_ms=%.3f stress=%d\n",
                        (unsigned long long)rt_.p2p_cmds(), p2p_ms, int(md_.host_tier_opts.p2p_pull_stress));
            std::fflush(stdout);
        }
        rt_.shutdown();
        md_.host_arenas.clear();
    }

    const ServeOpts &opts() const { return opts_; }
    bool vision_loaded() const { return vis_.loaded; }
    uint32_t active_count() const {
        uint32_t n = 0u;
        for (const auto &s : slots_) n += s.active ? 1u : 0u;
        return n;
    }
    int find_free_slot() const {
        for (uint32_t u = 0u; u < opts_.max_users; ++u)
            if (!slots_[u].active) return int(u);
        return -1;
    }
    ActiveSlot &slot(uint32_t u) { return slots_[u]; }
    uint32_t max_users() const { return opts_.max_users; }
    uint64_t total_waves() const { return total_waves_; }
    const PagedPrefixCache &prefix_cache() const { return pcache_; }

    // Strata (tt/lab/capi): called after each Track 3 prefill chunk with the prompt rows read so far (it may throw to end the
    // request: the chunk's command has finished, so the device is idle), and a few read-only accessors.
    std::function<void(uint32_t)> on_prefill_chunk;
    uint32_t prefill_chunk_slot = 0u; // Strata (Q-L C1): the user slot whose Track 3 chunk on_prefill_chunk reports
    // tt-strata Q-L C3: with other users decoding, a Track 3 suffix is read in segments of this many tokens (a multiple of 4096; 0 =
    // one read), and on_interleave(admitting slot) runs between them (the C API: decode rounds for the others, their tokens out).
    std::function<void(uint32_t)> on_interleave;
    void set_prefill_segment(uint32_t tokens) { prefill_segment_ = tokens - tokens % 4096u; }
    uint32_t prefill_segment() const { return prefill_segment_; }
    // tt-strata Q-L C3: one round for every active slot not in skip_mask (bit u = slot u), as step_active does for all.
    void step_others(uint32_t skip_mask) {
        uint32_t aslots[TT_BM_MAX_BATCH]{};
        uint32_t B = 0u;
        for (uint32_t v = 0u; v < opts_.max_users; ++v)
            if (slots_[v].active && !slots_[v].finished && !slots_[v].client_disconnected && ((skip_mask >> v) & 1u) == 0u)
                aslots[B++] = v;
        if (B == 0u) return;
        ++total_waves_;
        if (B == 1u && opts_.mtp_k == 0u && aslots[0] == 0u) step_track1_decode(slots_[0]);
        else step_bm_batch(aslots, B);
    }
    const q38uni::DramBudgetBreakdown &dram_budget() const { return md_.budget; } // Strata (Q-L C1): user state, prefix pool
    uint32_t dram_total_mb() const { return md_.budget.total_mb; }
    uint32_t prefill_aiclk_mhz() const { return rt_.prefill_aiclk_mhz(); }
    bool decode_on_batch_mtp() const { return !(opts_.max_users == 1u && opts_.mtp_k == 0u); }
    // the PLE table in anonymous memory (gdn's PleTableMemory, read whole at load): its size, load time and row format
    size_t ple_table_bytes() const { return fast_ple_.memory().size(); }
    double ple_load_s() const { return fast_ple_.memory().load_seconds(); }
    double ttq_ahead_s() const { return ttq_ahead_s_; } // the .ttq's read-ahead time; -1: the uploads finished first
    bool ple_table_iq4_nl() const { return fast_ple_.memory().format() == PleRowFormat::iq4_nl; }
    const q38slots::HostTierStats &host_tier_stats() const { return host_tier_.stats(); }
    PrefixHostTier::Stats prefix_host_stats() const { return ptier_.stats(); } // tt-strata Q-L C2-1
    uint64_t prefix_host_capacity() const { return ptier_.capacity(); }
    PrefixSsdTier::Stats prefix_ssd_stats() const { return pssd_.stats(); } // tt-strata Q-L C2-2
    uint64_t prefix_file_fp() const { return prefix_file_fingerprint(ppl_, rt_.num_chips(), prefix_model_id_); }
    // tt-strata Q-L C2-3 (SAVE): the conversation the engine holds, copied out of the GDDR6 prefix cache (which is unchanged): the
    // longest entry that is a prefix of conv (the last request's prompt and the tokens its client got: the state the client's next turn
    // can continue; an MTP round may have run past the reply's end), else the newest entry; and, when it differs, the entry at the end
    // of that request's prompt (prompt_len tokens: the turn checkpoint a re-rendered history still matches). Empty when the prefix cache
    // is off or empty.
    std::vector<PrefixHostTier::HEntry> export_session(const std::vector<int32_t> &conv, size_t prompt_len) {
        std::vector<PrefixHostTier::HEntry> out;
        if (!pcache_.enabled()) return out;
        int ia = -1, ib = -1;
        if (!conv.empty()) {
            size_t m = 0u;
            ia = pcache_.peek_longest_prefix(conv, {}, "", m, true);
            if (prompt_len >= PagedPrefixCache::kMinPrefixTokens && prompt_len <= conv.size()) {
                const std::vector<int32_t> head(conv.begin(), conv.begin() + ptrdiff_t(prompt_len));
                size_t mb = 0u;
                const int j = pcache_.peek_longest_prefix(head, {}, "", mb, true);
                if (j >= 0 && mb == prompt_len) ib = j;
            }
        }
        if (ia < 0) ia = pcache_.newest_entry();
        if (ia < 0) return out;
        std::vector<int> picks{ia};          // the end state, then the turn checkpoint when it is another entry
        if (ib >= 0 && ib != ia) picks.push_back(ib);
        for (int i : picks) {
            const auto &e = pcache_.entry(size_t(i));
            PrefixHostTier::HEntry h{};
            h.tokens = e.tokens;
            h.media_keys = e.media_keys;
            h.cache_key = e.cache_key;
            h.ple_prev[0] = e.ple_prev[0];
            h.ple_prev[1] = e.ple_prev[1];
            h.has_hres = e.has_hres;
            h.n_pages = uint32_t(e.kv_pages.size());
            const uint64_t per_chip = ppl_.snap_bytes() + uint64_t(h.n_pages) * ppl_.page_bytes();
            h.chip_blob.assign(rt_.num_chips(), std::vector<uint8_t>(per_chip));
            PrefixIo io{rt_};
            for (size_t c = 0u; c < rt_.num_chips(); ++c) // serial: a save is rare and not on a request's path
                prefix_pool_copy(io, c, ppl_, uint32_t(i), e.kv_pages.data(), e.kv_pages.size(), h.chip_blob[c].data(), true);
            h.bytes = per_chip * rt_.num_chips();
            out.push_back(std::move(h));
        }
        return out;
    }
    // tt-strata Q-L C2-3 (RESTORE): puts h into the GDDR6 prefix cache (a slot and pages prepare_save plans; its own evictions spill
    // first), so the next request that continues it restores it. False when the prefix cache is off or has no room.
    bool import_prefix(const PrefixHostTier::HEntry &h) {
        if (!pcache_.enabled() || h.chip_blob.size() != rt_.num_chips()) return false;
        const auto sp = pcache_.prepare_save(h.tokens, h.tokens.size(), h.media_keys, h.cache_key, h.ple_prev, h.has_hres);
        drain_prefix_spills();
        if (sp.slot < 0) {
            size_t m = 0u; // already there: the same prefix is cached
            const int ex = pcache_.peek_longest_prefix(h.tokens, h.media_keys, h.cache_key, m, true);
            return ex >= 0 && m == h.tokens.size();
        }
        PrefixIo io{rt_};
        try {
            ptier_.write_back(io, rt_.num_chips(), ppl_, uint32_t(sp.slot), sp.page_ids, sp.kv_start_page, h);
        } catch (...) {
            pcache_.abort_save(sp.slot);
            throw;
        }
        return true;
    }
    uint64_t prefix_ssd_capacity() const { return pssd_.capacity(); }
    // The prompt tokens a request would reuse: the GDDR6 match, or a RAM entry that the admission would write back (Strata's RESUME).
    size_t plan_prefix(const std::vector<int32_t> &tokens, const std::string &key) const {
        if (!pcache_.enabled() || tokens.size() < 2u) return 0u;
        size_t g = 0u, h = 0u, d = 0u;
        pcache_.peek_longest_prefix(tokens, {}, key, g, false);
        if (ptier_.enabled()) ptier_.find(tokens, {}, key, h);
        if (pssd_.enabled()) pssd_.find(tokens, {}, key, d);
        const size_t best = std::max(h, d);
        return (best > 0u && best >= g + ptier_.restore_min()) ? best : g;
    }
    double p2p_avg_ms() const {
        return rt_.p2p_cmds() ? ((double(rt_.p2p_cycles_sum()) / double(rt_.p2p_cmds())) / 1350000.0) : 0.0;
    }

    // Flush all live L1 GDN / CONV_B8 / MTP H_res state to DRAM before switching images or running Vision!
    void flush_all_l1_to_dram(bool flush_mtp_hres) {
        if (rt_.active_image() == q38uni::ActiveImage::decode) {
            if (l1_gdn_slot_ == 0) {
                Q38CacheCopyDesc cc = make_cc_base(0u, 0u);
                cc.mode = TT_Q38_CC_MODE_SYNC_L1;
                cc.flags = TT_Q38_CC_FLAG_FLUSH_L1;
                rt_.run_cache_copy(cc, nullptr, 0u, false);
                l1_gdn_slot_ = -1;
            }
            return;
        }
        if (rt_.active_image() != q38uni::ActiveImage::batch_mtp) return;

        if (flush_mtp_hres && opts_.mtp_k > 0u && bm_prev_rows_ > 0u) {
            uint32_t mslots[TT_BM_MAX_BATCH]{};
            uint32_t n = 0u;
            for (uint32_t u = 0u; u < opts_.max_users; ++u) {
                if (slots_[u].active && slots_[u].mtp_hres_valid && !slots_[u].finished && slots_[u].pos > 0u)
                    mslots[n++] = u;
            }
            if (n > 0u) {
                BmCmd mpc{};
                mpc.op = TT_BM_OP_MTP_PREFILL;
                mpc.rows = n;
                mpc.batch_size = n;
                mpc.rows_per_u = 1u;
                mpc.arg0 = bm_prev_rows_;
                mpc.flags = opts_.kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u;
                for (uint32_t i = 0u; i < n; ++i) {
                    const auto &s = slots_[mslots[i]];
                    mpc.user_slot[i] = mslots[i];
                    mpc.user_pos[i] = s.pos - 1u;
                    mpc.user_rb_slot[i] = s.h_row;
                    mpc.token_ids[i] = s.cur_tok;
                }
                BmStatus mst{};
                rt_.run_bm_cmd_fast(mpc, mst, [](uint32_t) {}, 30.0);
            }
            for (auto &s : slots_) s.mtp_hres_valid = false;
            bm_prev_rows_ = 0u;
        }
        if (l1_gdn_slot_ >= 0) {
            Q38CacheCopyDesc cc = make_cc_base(uint32_t(l1_gdn_slot_), 0u);
            cc.mode = TT_Q38_CC_MODE_SYNC_L1;
            cc.flags = TT_Q38_CC_FLAG_FLUSH_L1;
            rt_.run_cache_copy(cc, nullptr, 0u, true);
            l1_gdn_slot_ = -1;
        }
        for (uint32_t u = 0u; u < opts_.max_users; ++u) {
            if (b8_conv_live_ & (1u << u)) {
                Q38CacheCopyDesc cc = make_cc_base(u, 0u);
                cc.mode = TT_Q38_CC_MODE_SYNC_L1;
                cc.flags = TT_Q38_CC_FLAG_FLUSH_L1 | TT_Q38_CC_FLAG_SYNC_B8_CONV;
                rt_.run_cache_copy(cc, nullptr, 0u, false);
            }
        }
        b8_conv_live_ = 0u;
    }

    void ensure_image(q38uni::ActiveImage target) {
        if (rt_.active_image() == target) return;
        flush_all_l1_to_dram(true);
        rt_.switch_image(target);
        l1_gdn_slot_ = -1;
        b8_conv_live_ = 0u;
        bm_prev_rows_ = 0u;
        for (auto &s : slots_) s.mtp_hres_valid = false;
    }

    // Defined in `qwen38_engine_step.h` to keep every header strictly <= 250 lines!
    void prepare_multimodal_prompt(const Json &messages, const Json *tools, ParsedRequest &req);
    void admit_request(uint32_t u, ParsedRequest &&req);
    void admit_batch(std::vector<std::pair<uint32_t, ParsedRequest>> &reqs);
    void step_active();
    void release_slot(uint32_t u, bool save_turn_cache);

  private:
    // tt-strata Q-L C2-1: the host's BAR4 path to a chip's GDDR6 for the prefix host tier (ring position r = chip).
    struct PrefixIo {
        q38uni::Qwen38UnifiedRuntime &rt;
        void read_dram(size_t chip, uint32_t ch, uint64_t off, void *p, uint64_t n) { rt.session().read_dram(chip, ch, off, p, size_t(n)); }
        void write_dram(size_t chip, uint32_t ch, uint64_t off, const void *p, uint64_t n) {
            rt.session().write_dram(chip, ch, off, p, size_t(n));
        }
    };
    // Copies every entry the GDDR6 cache evicted since the last call into host RAM, before the device writes its slot or pages.
    void drain_prefix_spills() {
        auto ev = pcache_.take_evicted();
        if (!ptier_.enabled()) return;
        PrefixIo io{rt_};
        for (const auto &se : ev) {
            const auto before = ptier_.stats();
            if (ptier_.spill(io, rt_.num_chips(), ppl_, uint32_t(se.first), se.second)) {
                const auto after = ptier_.stats();
                std::printf("[serve] prefix host tier: kept %zu tokens (%.1f MiB) in RAM in %.1f ms; RAM tier %llu entries, %.1f MiB\n",
                            se.second.tokens.size(), double(after.spill_bytes - before.spill_bytes) / 1048576.0,
                            after.spill_ms - before.spill_ms, (unsigned long long)after.entries, double(after.bytes) / 1048576.0);
                std::fflush(stdout);
            }
        }
    }
    // On admission: a host entry that beats the GDDR6 match by restore_min tokens goes back into a GDDR6 slot (prepare_save plans it,
    // its own evictions are spilled first), so the normal lookup that follows finds it.
    void restore_prefix_from_host(const ParsedRequest &req) {
        if (!ptier_.enabled() || req.prompt_tokens.size() < 2u) return;
        size_t g = 0u, h = 0u, d = 0u;
        pcache_.peek_longest_prefix(req.prompt_tokens, req.media_keys, req.cache_key, g, false);
        const int hi = ptier_.find(req.prompt_tokens, req.media_keys, req.cache_key, h);
        const int di = pssd_.enabled() ? pssd_.find(req.prompt_tokens, req.media_keys, req.cache_key, d) : -1;
        const bool from_ssd = di >= 0 && d > h; // RAM wins a tie
        if (from_ssd ? (d < g + ptier_.restore_min()) : (hi < 0 || h < g + ptier_.restore_min())) return;
        PrefixHostTier::HEntry he{};
        if (from_ssd) {
            const auto before = pssd_.stats();
            try {
                he = pssd_.take(di);
            } catch (const std::exception &x) { // a file that cannot be read back: the request is read in full instead
                std::printf("[serve] prefix SSD tier: %s; the entry is dropped\n", x.what());
                std::fflush(stdout);
                return;
            }
            const auto after = pssd_.stats();
            std::printf("[serve] prefix SSD tier: read %zu tokens (%.1f MiB) back from SSD in %.1f ms\n", he.tokens.size(),
                        double(after.loaded_bytes - before.loaded_bytes) / 1048576.0, after.load_ms - before.load_ms);
            std::fflush(stdout);
        } else {
            he = ptier_.take(hi);
        }
        const auto sp = pcache_.prepare_save(he.tokens, he.tokens.size(), he.media_keys, he.cache_key, he.ple_prev, he.has_hres);
        drain_prefix_spills();
        if (sp.slot < 0) { // no room (or already there): keep it in RAM
            ptier_.put(std::move(he));
            return;
        }
        PrefixIo io{rt_};
        const auto before = ptier_.stats();
        try {
            ptier_.write_back(io, rt_.num_chips(), ppl_, uint32_t(sp.slot), sp.page_ids, sp.kv_start_page, he);
        } catch (...) {
            pcache_.abort_save(sp.slot);
            throw;
        }
        const auto after = ptier_.stats();
        std::printf("[serve] prefix host tier: wrote %zu tokens back from RAM (%.1f MiB, %u of %u pages shared in GDDR6) in %.1f ms\n",
                    he.tokens.size(), double(after.restore_bytes - before.restore_bytes) / 1048576.0, sp.kv_start_page,
                    sp.total_pages, after.restore_ms - before.restore_ms);
        std::fflush(stdout);
    }

    Q38CacheCopyDesc make_cc_base(uint32_t uslot, uint32_t snap_slot) const {
        Q38CacheCopyDesc cc{};
        cc.uslot = uslot;
        cc.snap_slot = snap_slot;
        cc.num_layers = TT_Q38_LAYERS;
        cc.has_mtp = (opts_.mtp_k > 0u) ? 1u : 0u;
        cc.kv_blk_bytes = md_.pool.kv_blk_bytes;
        cc.active_hres_addr = md_.pool.handoff_hres_base + uslot * 10240u;
        cc.pool_gdn_state = md_.pool.pool_gdn_state;
        cc.pool_gdn_conv = md_.pool.pool_gdn_conv;
        cc.pool_qsa_tail = md_.pool.pool_qsa_tail;
        cc.pool_ple_hist = md_.pool.pool_ple_hist;
        cc.pool_hres = md_.pool.pool_hres;
        cc.pool_kv_pages = md_.pool.pool_kv_pages;
        cc.pool_ik_pages = md_.pool.pool_ik_pages;
        cc.qsa_layer_cnt = md_.pool.qsa_layer_cnt;
        cc.gdn_layer_cnt = md_.pool.gdn_layer_cnt;
        return cc;
    }

    void emit_token(ActiveSlot &s, int32_t tok);
    void finalize_slot_output(ActiveSlot &s);
    void save_slot_snapshot(uint32_t u, bool copy_hres);
    void run_prefill_track3(ActiveSlot &s, uint32_t start_pos, uint32_t end_pos, bool compute_head,
                            int32_t &out_top1);
    void run_prefill_track3_packed(ActiveSlot *segs[4], uint32_t n_segs, uint32_t pos0, uint32_t seg_len);
    void run_suffix_bm(ActiveSlot &s, uint32_t start_pos, uint32_t end_pos, bool compute_head, int32_t &out_tok);
    void step_track1_decode(ActiveSlot &s);
    void step_bm_batch(const uint32_t *aslots, uint32_t B);
    void on_decode_step_done(uint32_t rows) {
        if (!md_.host_tier_opts.enabled() || md_.route_log_dram_addr == 0u) return;
        md_.slots.on_done(rt_.last_cmd_epoch());
        const uint32_t rstride = (rows <= 5u) ? TT_Q38_RLOG_STRIDE_SMALL : TT_Q38_RLOG_STRIDE_LARGE;
        rt_.session().read_dram(0u, 0u, md_.route_log_dram_addr, rlog_buf_.data(),
                                size_t(TT_Q38_RLOG_LAYERS) * rstride);
        host_tier_.record_route_log(rlog_buf_.data(), rstride);
        if (host_tier_.step_adapt_due()) {
            uint32_t new_gen = rt_.expert_gen();
            if (host_tier_.run_adapt_cycle(rt_.session(), md_.slots, md_.host_lay, md_.host_arenas,
                                           md_.moe_layer_addrs, md_.slot_tab_addr, md_.slot_gen_stride,
                                           rt_.next_cmd_epoch(), new_gen) > 0u) {
                rt_.set_expert_gen(new_gen);
            }
        }
    }
    void on_prefill_chunk_done(bool settle_now) {
        if (!md_.host_tier_opts.enabled() || md_.pf_hist_dram_addr == 0u) return;
        md_.slots.on_done(rt_.last_cmd_epoch());
        rt_.session().read_dram(0u, 0u, md_.pf_hist_dram_addr, pf_hist_buf_.data(), TT_Q38_PF_HIST_BYTES);
        host_tier_.record_pf_hist(pf_hist_buf_.data(), &md_.slots, 64u);
        if (settle_now && host_tier_.opts().adapt_every > 0u && host_tier_.opts().adapt_swaps > 0u) {
            uint32_t new_gen = rt_.expert_gen();
            if (host_tier_.run_adapt_cycle(rt_.session(), md_.slots, md_.host_lay, md_.host_arenas,
                                           md_.moe_layer_addrs, md_.slot_tab_addr, md_.slot_gen_stride,
                                           rt_.next_cmd_epoch(), new_gen) > 0u) {
                rt_.set_expert_gen(new_gen);
            }
        }
    }

    ServeOpts opts_{};
    q38uni::Qwen38UnifiedRuntime rt_;
    q38uni::UnifiedModelDesc md_;
    q38slots::HostExpertTier host_tier_;
    std::vector<uint8_t> rlog_buf_;
    q38lane::CpuLaneStats lane_prev_{}; // Q-L B3: the CPU lane's counters at the last request's summary line
    std::vector<uint16_t> pf_hist_buf_;
    q38uni::UnifiedVisionTower vis_;
    PagedPrefixCache pcache_;
    PrefixHostTier ptier_;  // tt-strata Q-L C2-1
    PrefixSsdTier pssd_;    // tt-strata Q-L C2-2
    std::string prefix_model_id_;
    PrefixPoolLayout ppl_{};
    q38bm_dev::BmFastPleTable fast_ple_;
    ServeSamplerPool samp_;
    ServeGrammarPool gram_;
    std::vector<ActiveSlot> slots_;
    std::vector<uint16_t> ple_flat_, ple_tiled_;
    std::vector<uint8_t> pf_ple_cbs_[2][4][8]; // Persistent Track 3 PLE buffers (zero per-call page faults!)
    int l1_gdn_slot_ = -1;
    uint8_t b8_conv_live_ = 0u;
    uint32_t bm_prev_rows_ = 0u;
    uint64_t total_waves_ = 0u;
    uint32_t prefill_segment_ = 0u; // tt-strata Q-L C3
    double ttq_ahead_s_ = -1.0;
};

} // namespace q38srv

#include "qwen38_engine_step.h"
