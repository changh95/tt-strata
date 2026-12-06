// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Per-slot Track 4 sampling, full-vocab device penalty bitmasks (`ShardedStripMask`),
// and Leviathan/Chen lossless MTP rejection sampling pool for unified `tt-lab serve` (`B = 1..8`).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "qwen38_sampler.h"
#include "qwen38_strip_mask.h"
#include "qwen38_unified_load.h"
#include "qwen38_unified_rt.h"

namespace q38srv {

struct BatchPenaltyMode {
    bool any_non_greedy = false;
    bool dev_pres = false;
    bool dev_rep = false;
    bool dev_lse = false;
    float pres = 0.0f;
    float rep = 1.0f;
    float inv_rep = 1.0f;
    float inv_t = 1.0f;
};

class ServeSamplerPool {
  public:
    void init(q38uni::Qwen38UnifiedRuntime &rt, const q38uni::UnifiedModelDesc &md, uint32_t max_users) {
        max_users_ = max_users;
        samplers_.assign(max_users, q38::TokenSampler{});
        gen_mask_.init(rt.num_chips(), md.bm_gd.lm_head_strips, max_users);
        ctx_mask_.init(rt.num_chips(), md.bm_gd.lm_head_strips, max_users);
        std::memset(dirty_gen_, 0, sizeof(dirty_gen_));
        std::memset(dirty_ctx_, 0, sizeof(dirty_ctx_));
        slot_use_pres_.assign(max_users, false);
        slot_use_rep_.assign(max_users, false);
    }

    void reset_slot(q38uni::Qwen38UnifiedRuntime &rt, const q38uni::UnifiedModelDesc &md, uint32_t uslot,
                    const q38::SamplerParams &sp, const std::vector<int32_t> &prompt_toks) {
        samplers_[uslot] = q38::TokenSampler(sp);
        const bool up = (sp.presence_penalty != 0.0f);
        const bool ur = (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f);
        slot_use_pres_[uslot] = up;
        slot_use_rep_[uslot] = ur;
        for (int32_t t : prompt_toks) samplers_[uslot].observe_prompt(t);
        if (up) {
            gen_mask_.clear_host_slot(uslot);
            gen_mask_.upload_slot(rt.session(), md.bm_gd.gen_mask_dram_addr, uslot);
        }
        if (ur) {
            ctx_mask_.clear_host_slot(uslot);
            for (int32_t t : prompt_toks) {
                uint32_t c, ch, off, u32;
                ctx_mask_.set_bit(uslot, t, c, ch, off, u32);
            }
            ctx_mask_.upload_slot(rt.session(), md.bm_gd.ctx_mask_dram_addr, uslot);
        }
    }

    q38::TokenSampler &slot_sampler(uint32_t uslot) { return samplers_[uslot]; }
    const q38::TokenSampler &slot_sampler(uint32_t uslot) const { return samplers_[uslot]; }

    void observe_token(q38uni::Qwen38UnifiedRuntime &rt, const q38uni::UnifiedModelDesc &md, uint32_t uslot,
                       int32_t tok) {
        samplers_[uslot].observe(tok);
        if (slot_use_pres_[uslot]) {
            gen_mask_.set_and_write(rt.session(), md.bm_gd.gen_mask_dram_addr, uslot, tok, dirty_gen_);
        }
        if (slot_use_rep_[uslot]) {
            ctx_mask_.set_and_write(rt.session(), md.bm_gd.ctx_mask_dram_addr, uslot, tok, dirty_ctx_);
        }
    }

    void flush_masks(q38uni::Qwen38UnifiedRuntime &rt, const q38uni::UnifiedModelDesc &md) {
        gen_mask_.flush_dirty(rt.session(), md.bm_gd.gen_mask_dram_addr, dirty_gen_);
        ctx_mask_.flush_dirty(rt.session(), md.bm_gd.ctx_mask_dram_addr, dirty_ctx_);
    }

    // Decide whether device-side penalties/LSE can run across `slots[0..B-1]` (requires uniform scalar params).
    BatchPenaltyMode analyze_batch(const uint32_t *slots, uint32_t B) const {
        BatchPenaltyMode m{};
        if (B == 0u) return m;
        bool same_pres = true, same_rep = true, same_lse = true;
        const auto &p0 = samplers_[slots[0]].params;
        for (uint32_t i = 0u; i < B; ++i) {
            const auto &p = samplers_[slots[i]].params;
            if (!p.is_greedy_exact()) m.any_non_greedy = true;
            if (p.presence_penalty != p0.presence_penalty) same_pres = false;
            if (p.repetition_penalty != p0.repetition_penalty) same_rep = false;
            if (p.needs_full_vocab_lse() != p0.needs_full_vocab_lse() || p.temperature != p0.temperature)
                same_lse = false;
        }
        if (same_pres && p0.presence_penalty != 0.0f) {
            m.dev_pres = true;
            m.pres = p0.presence_penalty;
        }
        if (same_rep && p0.repetition_penalty != 1.0f && p0.repetition_penalty > 0.0f) {
            m.dev_rep = true;
            m.rep = p0.repetition_penalty;
            m.inv_rep = 1.0f / p0.repetition_penalty;
        }
        if (same_lse && p0.needs_full_vocab_lse()) {
            m.dev_lse = true;
            m.inv_t = 1.0f / p0.temperature;
        }
        return m;
    }

    void apply_bm_cmd_flags(BmCmd &cmd, const BatchPenaltyMode &m, bool compute_head) const {
        if (!compute_head || !m.any_non_greedy) return;
        cmd.flags |= TT_BM_FLAG_NEED_TOP32;
        if (m.dev_pres) cmd.flags |= TT_BM_FLAG_PEN_PRESENCE;
        if (m.dev_rep) cmd.flags |= TT_BM_FLAG_PEN_REPETITION;
        if (m.dev_lse) cmd.flags |= TT_BM_FLAG_NEED_LSE;
        cmd.presence_penalty = m.pres;
        cmd.repetition_penalty = m.rep;
        cmd.inv_repetition_penalty = m.inv_rep;
        cmd.inv_temperature = m.inv_t;
    }

    void sample_bm_plain_rows(q38uni::Qwen38UnifiedRuntime &rt, const q38uni::UnifiedModelDesc &md,
                              const uint32_t *slots, uint32_t B, const BatchPenaltyMode &m,
                              const BmStatus &st_greedy, int32_t *out_toks, const bool *need_sample = nullptr) {
        if (!m.any_non_greedy) {
            for (uint32_t i = 0u; i < B; ++i) {
                if (need_sample && !need_sample[i]) continue;
                out_toks[i] = st_greedy.top1_tok[i];
                samplers_[slots[i]].observe(out_toks[i]);
            }
            return;
        }
        Qwen38Top32 t32[TT_BM_MAX_BATCH];
        float lm[TT_BM_MAX_BATCH]{}, ls[TT_BM_MAX_BATCH]{};
        rt.read_bm_top32_rows(B, t32, m.dev_lse ? lm : nullptr, m.dev_lse ? ls : nullptr, md.bm_gd.top32_dram_addr);
        for (uint32_t i = 0u; i < B; ++i) {
            if (need_sample && !need_sample[i]) continue;
            const uint32_t u = slots[i];
            const q38::LsePair lse{m.dev_lse && ls[i] > 0.0f, lm[i], ls[i]};
            const q38::FilteredDist d = samplers_[u].build_dist(t32[i], lse, m.dev_pres, nullptr, 0, int(m.dev_rep));
            out_toks[i] = samplers_[u].sample_dist(d);
            observe_token(rt, md, u, out_toks[i]);
        }
        flush_masks(rt, md);
    }

    void run_bm_sampled_draft(q38uni::Qwen38UnifiedRuntime &rt, const q38uni::UnifiedModelDesc &md,
                              const uint32_t *slots, uint32_t B, uint32_t K, uint32_t prev_rows,
                              const uint32_t *user_pos, const uint32_t *h_row, const int32_t *cur_tok, bool kv_bfp4,
                              const BatchPenaltyMode &m, int32_t *draft_toks,
                              q38::FilteredDist q_draft[TT_BM_MAX_BATCH][TT_BM_MAX_MTP_K]) {
        int32_t step_in[TT_BM_MAX_BATCH]{};
        for (uint32_t i = 0u; i < B; ++i) step_in[i] = cur_tok[i];
        Qwen38Top32 t32[TT_BM_MAX_BATCH];
        float lm[TT_BM_MAX_BATCH]{}, ls[TT_BM_MAX_BATCH]{};
        for (uint32_t j = 0u; j < K; ++j) {
            BmCmd dcmd{};
            dcmd.op = TT_BM_OP_MTP_DRAFT;
            dcmd.rows = B;
            dcmd.batch_size = B;
            dcmd.rows_per_u = 1u;
            dcmd.arg0 = 1u;
            dcmd.arg1 = (j == 0u) ? prev_rows : B;
            dcmd.arg3 = j;
            dcmd.flags = kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u;
            apply_bm_cmd_flags(dcmd, m, true);
            for (uint32_t i = 0u; i < B; ++i) {
                dcmd.user_slot[i] = slots[i];
                dcmd.user_pos[i] = (user_pos[i] - 1u) + j;
                dcmd.user_rb_slot[i] = (j == 0u) ? h_row[i] : i;
                dcmd.token_ids[i] = step_in[i];
                dcmd.spec_pen_cnt[i] = j;
                for (uint32_t p = 0u; p < j; ++p) dcmd.spec_pen_toks[i][p] = draft_toks[i * K + p];
            }
            BmStatus dst{};
            rt.run_bm_cmd_fast(dcmd, dst, [](uint32_t) {}, 30.0);
            rt.read_bm_top32_rows(B, t32, m.dev_lse ? lm : nullptr, m.dev_lse ? ls : nullptr, md.bm_gd.top32_dram_addr);
            for (uint32_t i = 0u; i < B; ++i) {
                const uint32_t u = slots[i];
                const q38::LsePair lse{m.dev_lse && ls[i] > 0.0f, lm[i], ls[i]};
                q_draft[i][j] =
                    samplers_[u].build_dist(t32[i], lse, m.dev_pres, draft_toks + i * K, int(j), int(m.dev_rep));
                const int32_t dt = samplers_[u].sample_dist(q_draft[i][j]);
                draft_toks[i * K + j] = dt;
                step_in[i] = dt;
            }
        }
    }

    void verify_bm_mtp(q38uni::Qwen38UnifiedRuntime &rt, const q38uni::UnifiedModelDesc &md, const uint32_t *slots,
                       uint32_t B, uint32_t K, const BatchPenaltyMode &m, const BmStatus &st_greedy,
                       const int32_t *draft_toks, const q38::FilteredDist q_draft[TT_BM_MAX_BATCH][TT_BM_MAX_MTP_K],
                       uint32_t *matched_out, int32_t *final_tok_out) {
        const uint32_t R_u = K + 1u;
        if (!m.any_non_greedy) {
            for (uint32_t i = 0u; i < B; ++i) {
                uint32_t mt = 0u;
                while (mt < K && st_greedy.top1_tok[i * R_u + mt] == draft_toks[i * K + mt]) ++mt;
                matched_out[i] = mt;
                final_tok_out[i] = st_greedy.top1_tok[i * R_u + mt];
                for (uint32_t k = 0u; k < mt; ++k) samplers_[slots[i]].observe(draft_toks[i * K + k]);
                samplers_[slots[i]].observe(final_tok_out[i]);
            }
            return;
        }
        Qwen38Top32 t32[TT_BM_MAX_ROWS];
        float lm[TT_BM_MAX_ROWS]{}, ls[TT_BM_MAX_ROWS]{};
        rt.read_bm_top32_rows(B * R_u, t32, m.dev_lse ? lm : nullptr, m.dev_lse ? ls : nullptr,
                              md.bm_gd.top32_dram_addr);
        for (uint32_t i = 0u; i < B; ++i) {
            const uint32_t u = slots[i];
            uint32_t mt = 0u;
            int32_t emit_final = 0;
            bool rejected = false;
            for (uint32_t j = 0u; j < K; ++j) {
                const uint32_t r = i * R_u + j;
                const q38::LsePair lse{m.dev_lse && ls[r] > 0.0f, lm[r], ls[r]};
                const q38::FilteredDist pt =
                    samplers_[u].build_dist(t32[r], lse, m.dev_pres, draft_toks + i * K, int(j), int(m.dev_rep));
                int32_t corr = 0;
                if (samplers_[u].verify_speculative_step(pt, q_draft[i][j], draft_toks[i * K + j], corr)) {
                    ++mt;
                } else {
                    emit_final = corr;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                const uint32_t r = i * R_u + K;
                const q38::LsePair lse{m.dev_lse && ls[r] > 0.0f, lm[r], ls[r]};
                const q38::FilteredDist pb =
                    samplers_[u].build_dist(t32[r], lse, m.dev_pres, draft_toks + i * K, int(K), int(m.dev_rep));
                emit_final = samplers_[u].sample_dist(pb);
            }
            matched_out[i] = mt;
            final_tok_out[i] = emit_final;
            for (uint32_t k = 0u; k < mt; ++k) observe_token(rt, md, u, draft_toks[i * K + k]);
            observe_token(rt, md, u, emit_final);
        }
        flush_masks(rt, md);
    }

  private:
    uint32_t max_users_ = 0u;
    std::vector<q38::TokenSampler> samplers_;
    q38::ShardedStripMask gen_mask_, ctx_mask_;
    uint32_t dirty_gen_[4]{}, dirty_ctx_[4]{};
    std::vector<bool> slot_use_pres_, slot_use_rep_;
};

} // namespace q38srv
