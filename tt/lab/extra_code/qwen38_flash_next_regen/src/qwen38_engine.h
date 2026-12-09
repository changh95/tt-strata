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
#include <string>
#include <vector>

#include "qwen38_bm_dev_util.h"
#include "qwen38_hf_tok.h"
#include "qwen38_prefix_cache.h"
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
        // tt-strata: the .ttq into the page cache ahead of the uploads, alongside the PLE table's copy (strata_ttq_readahead.h)
        q38uni::TtqReadAhead ttq_ahead(opts.model_dir + "/model-bfp4e-bfp8d-mtp.ttq", &q38uni::g_load_abort);
        tokenizer.load(opts.model_dir + "/tokenizer.json");
        fast_ple_.open_table(opts.model_dir + "/ple-table.bin", 16u);
        TtqFile ttq((opts.model_dir + "/model-bfp4e-bfp8d-mtp.ttq").c_str());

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
        rt_.set_extra_flags(opts.bm_flags, opts.dec_flags);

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

        q38uni::load_unified_model(rt_, ttq, cfg, md_);
        ttq_ahead_s_ = ttq_ahead.finished() ? ttq_ahead.seconds() : -1.0;
        if (want_vis) {
            vis_.load(rt_, vis_path);
            md_.budget.vision_mb = vis_.dram_mb;
            md_.budget.total_mb = rt_.dram_used_mb();
        }
        pcache_.init(md_.pool.num_snap_slots, md_.pool.num_kv_pages);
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

    void shutdown() { rt_.shutdown(); }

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
    uint32_t dram_total_mb() const { return md_.budget.total_mb; }
    uint32_t prefill_aiclk_mhz() const { return rt_.prefill_aiclk_mhz(); }
    bool decode_on_batch_mtp() const { return !(opts_.max_users == 1u && opts_.mtp_k == 0u); }
    // the PLE table in anonymous memory (gdn's PleTableMemory, read whole at load): its size, load time and row format
    size_t ple_table_bytes() const { return fast_ple_.memory().size(); }
    double ple_load_s() const { return fast_ple_.memory().load_seconds(); }
    double ttq_ahead_s() const { return ttq_ahead_s_; } // the .ttq's read-ahead time; -1: the uploads finished first
    bool ple_table_iq4_nl() const { return fast_ple_.memory().format() == PleRowFormat::iq4_nl; }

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

    ServeOpts opts_{};
    q38uni::Qwen38UnifiedRuntime rt_;
    q38uni::UnifiedModelDesc md_;
    q38uni::UnifiedVisionTower vis_;
    PagedPrefixCache pcache_;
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
    double ttq_ahead_s_ = -1.0;
};

} // namespace q38srv

#include "qwen38_engine_step.h"
