// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Zero-overhead serving pool (`ServeGrammarPool`) managing the pre-indexed 248K `VocabGrammarIndex`,
// LRU state-hash allow-mask cache, and dirty-tracked batched BAR4 WC `ShardedStripMask` uploads!
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "qwen38_grammar_mask.h"
#include "qwen38_grammar_tools.h"
#include "qwen38_strip_mask.h"
#include "qwen38_unified_load.h"
#include "qwen38_unified_rt.h"

namespace q38srv {

class ServeGrammarPool {
  public:
    static constexpr size_t kCacheEntries = 64u;

    void init(const q38tok::HfBpeTokenizer &tok, const q38uni::Qwen38UnifiedRuntime &rt,
              const q38uni::UnifiedModelDesc &md) {
        vidx_.build_from_hf(tok, rt.num_chips(), md.bm_gd.lm_head_strips);
        shmask_.init(rt.num_chips(), md.bm_gd.lm_head_strips, TT_BM_MAX_ROWS);
        cache_.clear();
        cache_.resize(kCacheEntries);
        for (auto &e : cache_) {
            e.mask.assign(vidx_.mask_u16_count(), 0u);
            e.hyb_valid = false;
        }
        hyb_src_idx_.clear();
        if (rt.num_chips() == 4u && md.bm_gd.lm_head_strips == 3880u) {
            const uint32_t pcu = shmask_.per_ch_u16();
            hyb_src_idx_.assign(size_t(4u * 8u) * pcu, UINT32_MAX);
            auto src_of = [&](uint32_t gs) -> uint32_t {
                const uint32_t oc = gs / 3880u, os = gs - oc * 3880u;
                return (oc * 8u + (os & 7u)) * pcu + (os >> 3);
            };
            for (uint32_t c = 0u; c < 4u; ++c) {
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    const uint32_t dbase = (c * 8u + ch) * pcu;
                    for (uint32_t s = ch; s < TT_BM_DRAFT_HOT; s += 8u) {
                        const uint32_t gs = ((s < TT_BM_DRAFT_HOT_LOW) ? s : (s + TT_BM_DRAFT_COLD)) * 4u + c;
                        hyb_src_idx_[dbase + (s >> 3)] = src_of(gs);
                    }
                    for (uint32_t s = ch; s < TT_BM_DRAFT_COLD; s += 8u) {
                        const uint32_t gs = (TT_BM_DRAFT_HOT_LOW + s) * 4u + c;
                        hyb_src_idx_[dbase + (TT_BM_DRAFT_HOT >> 3) + (s >> 3)] = src_of(gs);
                    }
                }
            }
        }
        std::memset(dram_row_ver_, 0, sizeof(dram_row_ver_));
        next_ver_ = 1u;
        lru_tick_ = 1u;
    }

    const q38gram::VocabGrammarIndex &vocab() const { return vidx_; }

    void advance(q38gram::GrammarState &st, int32_t tok) const {
        if (!st.active()) return;
        if (!q38gram::step_grammar_token(vidx_, st, tok)) {
            // Defensive fallback on unexpected EOS/stop: mark Done so no further invalid step occurs.
            st.phase = q38gram::ThinkPhase::Done;
        }
    }

    uint64_t get_or_build_mask(const q38gram::GrammarState &st, const uint16_t *&out_ptr,
                               bool draft_hyb_order = false) {
        const uint64_t pid = st.prog ? st.prog->prog_id : 0u;
        const uint64_t sh = st.state_hash();
        const bool bhit = (st.phase == q38gram::ThinkPhase::InThink && st.prog && st.prog->think_budget > 0u &&
                           st.think_toks >= st.prog->think_budget);
        auto finish_entry = [&](CacheEntry &e) -> uint64_t {
            if (!draft_hyb_order || hyb_src_idx_.empty()) {
                out_ptr = e.mask.data();
                return e.ver;
            }
            if (!e.hyb_valid) {
                const size_t n = hyb_src_idx_.size();
                if (e.hyb_mask.size() != n) e.hyb_mask.resize(n);
                const uint16_t *src = e.mask.data();
                const uint32_t *lut = hyb_src_idx_.data();
                uint16_t *dst = e.hyb_mask.data();
                for (size_t i = 0u; i < n; ++i) {
                    const uint32_t si = lut[i];
                    dst[i] = (si == UINT32_MAX) ? 0u : src[si];
                }
                e.hyb_valid = true;
            }
            out_ptr = e.hyb_mask.data();
            return e.ver;
        };
        // Check LRU cache with EXACT state equality verification (Audit M8: zero 64-bit hash collision risk!).
        size_t victim = 0u;
        uint64_t min_tick = UINT64_MAX;
        for (size_t i = 0u; i < cache_.size(); ++i) {
            auto &e = cache_[i];
            if (e.ver != 0u && e.prog_id == pid && e.state_hash == sh && e.phase == st.phase &&
                e.budget_hit == bhit && e.threads == st.threads) {
                e.last_used = ++lru_tick_;
                return finish_entry(e);
            }
            if (e.ver == 0u || e.last_used < min_tick) {
                min_tick = (e.ver == 0u) ? 0u : e.last_used;
                victim = i;
            }
        }
        auto &dst = cache_[victim];
        q38gram::compute_allow_mask(vidx_, st, dst.mask.data());
        dst.prog_id = pid;
        dst.state_hash = sh;
        dst.phase = st.phase;
        dst.budget_hit = bhit;
        dst.threads = st.threads;
        dst.hyb_valid = false;
        dst.ver = ++next_ver_;
        dst.last_used = ++lru_tick_;
        return finish_entry(dst);
    }

    // Upload row 0 for Track 1 decode (skips PCIe completely when allow-mask version unchanged!).
    void stage_dec_mask(q38uni::Qwen38UnifiedRuntime &rt, const q38uni::UnifiedModelDesc &md,
                        const q38gram::GrammarState &st) {
        if (!st.active()) return;
        const uint16_t *ptr = nullptr;
        const uint64_t ver = get_or_build_mask(st, ptr);
        if (ver == dram_row_ver_[0]) return;
        shmask_.write_raw_slot_noflush(rt.session(), md.dec_gd.grammar_mask_dram_addr, 0u, ptr);
        shmask_.flush_all_channels(rt.session(), md.dec_gd.grammar_mask_dram_addr);
        dram_row_ver_[0] = ver;
    }

    // Upload only changed constrained rows out of `row_states[0..rows-1]` with ONE batched BAR4 flush!
    // When `draft_hyb_order` is true (4-chip 3880-strip Hybrid BFP8/BFP4 MTP draft), permutes strip masks to match
    // `[Hot 264 BFP8][Cold 3616 BFP4]` stride-sharded draft layout (`gs = s * 4 + c`) and tags `dram_row_ver_[r]`!
    uint32_t stage_bm_masks(q38uni::Qwen38UnifiedRuntime &rt, const q38uni::UnifiedModelDesc &md,
                            const q38gram::GrammarState *const *row_states, uint32_t rows,
                            bool draft_hyb_order = false) {
        uint32_t rmask = 0u;
        bool wrote_any = false;
        const bool do_hyb = draft_hyb_order && !hyb_src_idx_.empty();
        for (uint32_t r = 0u; r < rows && r < TT_BM_MAX_ROWS; ++r) {
            if (!row_states[r] || !row_states[r]->active()) continue;
            rmask |= (1u << r);
            const uint16_t *ptr = nullptr;
            const uint64_t ver = get_or_build_mask(*row_states[r], ptr, do_hyb);
            const uint64_t tag_ver = ver | (do_hyb ? (1ull << 63) : 0ull);
            if (tag_ver == dram_row_ver_[r]) continue;
            shmask_.write_raw_slot_noflush(rt.session(), md.bm_gd.grammar_mask_dram_addr, r, ptr);
            dram_row_ver_[r] = tag_ver;
            wrote_any = true;
        }
        if (wrote_any) {
            shmask_.flush_all_channels(rt.session(), md.bm_gd.grammar_mask_dram_addr);
        }
        return rmask;
    }

  private:
    struct CacheEntry {
        uint64_t prog_id = 0u;
        uint64_t state_hash = 0u;
        q38gram::ThinkPhase phase = q38gram::ThinkPhase::Body;
        bool budget_hit = false;
        std::vector<q38gram::Thread> threads;
        uint64_t ver = 0u;
        uint64_t last_used = 0u;
        std::vector<uint16_t> mask;
        std::vector<uint16_t> hyb_mask;
        bool hyb_valid = false;
    };

    q38gram::VocabGrammarIndex vidx_;
    q38::ShardedStripMask shmask_;
    std::vector<CacheEntry> cache_;
    uint64_t dram_row_ver_[TT_BM_MAX_ROWS]{};
    uint64_t next_ver_ = 1u;
    uint64_t lru_tick_ = 1u;
    std::vector<uint32_t> hyb_src_idx_;
};

} // namespace q38srv
