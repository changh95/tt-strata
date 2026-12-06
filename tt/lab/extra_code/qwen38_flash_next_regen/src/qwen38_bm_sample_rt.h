// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host sampling & lossless Leviathan/Chen MTP speculative rejection sampling controller
// for Track 2 `qwen38-bm-run` (`B = 1..8`, `R <= 32`) using exact device-side `ShardedStripMask`.
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

#include "qwen38_bm_fw.h"
#include "qwen38_bm_rt.h"
#include "qwen38_sampler.h"
#include "qwen38_strip_mask.h"

namespace q38bm_dev {

struct BmSamplerSession {
    q38::SamplerParams params{};
    bool greedy_exact = true;
    bool use_pres = false;
    bool use_rep = false;
    bool need_lse = false;
    float inv_rep = 1.0f;
    float inv_t = 1.0f;
    std::vector<q38::TokenSampler> samplers;
    q38::ShardedStripMask gen_mask;
    q38::ShardedStripMask ctx_mask;
    uint32_t dirty_gen[4]{};
    uint32_t dirty_ctx[4]{};

    void init(q38bm_rt::Qwen38BmRuntime &rt, const BmGlobalDesc &gd, uint32_t B, const q38::SamplerParams &sp) {
        params = sp;
        greedy_exact = sp.is_greedy_exact();
        use_pres = (sp.presence_penalty != 0.0f);
        use_rep = (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f);
        need_lse = sp.needs_full_vocab_lse();
        inv_rep = use_rep ? (1.0f / sp.repetition_penalty) : 1.0f;
        inv_t = need_lse ? (1.0f / sp.temperature) : 1.0f;
        samplers.clear();
        samplers.reserve(B);
        for (uint32_t u = 0u; u < B; ++u) {
            q38::SamplerParams up = sp;
            const uint64_t base_s = sp.seed ? sp.seed : 42ull;
            up.seed = base_s + uint64_t(u) * 1000003ull;
            samplers.emplace_back(up);
        }
        if (use_pres || use_rep) {
            gen_mask.init(rt.num_chips(), gd.lm_head_strips, B);
            ctx_mask.init(rt.num_chips(), gd.lm_head_strips, B);
        }
    }

    void reset_prompts(q38bm_rt::Qwen38BmRuntime &rt, const BmGlobalDesc &gd,
                       const std::vector<std::vector<int32_t>> &prompts) {
        std::memset(dirty_gen, 0, sizeof(dirty_gen));
        std::memset(dirty_ctx, 0, sizeof(dirty_ctx));
        if (use_pres) {
            gen_mask.clear_and_upload_all(rt.session(), gd.gen_mask_dram_addr);
        }
        if (use_rep) {
            ctx_mask.clear_and_upload_all(rt.session(), gd.ctx_mask_dram_addr);
        }
        const uint32_t B = uint32_t(samplers.size());
        const uint64_t base_s = params.seed ? params.seed : 42ull;
        for (uint32_t u = 0u; u < B; ++u) {
            samplers[u].reset(base_s + uint64_t(u) * 1000003ull);
            for (int32_t pt : prompts[u]) {
                samplers[u].observe_prompt(pt);
                if (use_rep) {
                    ctx_mask.set_and_write(rt.session(), gd.ctx_mask_dram_addr, u, pt, dirty_ctx);
                }
            }
        }
        if (use_rep) {
            ctx_mask.flush_dirty(rt.session(), gd.ctx_mask_dram_addr, dirty_ctx);
        }
    }

    void fill_cmd_penalties(BmCmd &cmd, bool compute_head) const {
        if (!compute_head || greedy_exact) {
            return;
        }
        cmd.flags |= TT_BM_FLAG_NEED_TOP32;
        if (use_pres) {
            cmd.flags |= TT_BM_FLAG_PEN_PRESENCE;
        }
        if (use_rep) {
            cmd.flags |= TT_BM_FLAG_PEN_REPETITION;
        }
        if (need_lse) {
            cmd.flags |= TT_BM_FLAG_NEED_LSE;
        }
        cmd.presence_penalty = params.presence_penalty;
        cmd.repetition_penalty = params.repetition_penalty;
        cmd.inv_repetition_penalty = inv_rep;
        cmd.inv_temperature = inv_t;
    }

    void observe_accepted(q38bm_rt::Qwen38BmRuntime &rt, const BmGlobalDesc &gd, uint32_t u, int32_t tok) {
        samplers[u].observe(tok);
        if (use_pres) {
            gen_mask.set_and_write(rt.session(), gd.gen_mask_dram_addr, u, tok, dirty_gen);
        }
        if (use_rep) {
            ctx_mask.set_and_write(rt.session(), gd.ctx_mask_dram_addr, u, tok, dirty_ctx);
        }
    }

    void flush_masks(q38bm_rt::Qwen38BmRuntime &rt, const BmGlobalDesc &gd) {
        if (use_pres) {
            gen_mask.flush_dirty(rt.session(), gd.gen_mask_dram_addr, dirty_gen);
        }
        if (use_rep) {
            ctx_mask.flush_dirty(rt.session(), gd.ctx_mask_dram_addr, dirty_ctx);
        }
    }

    void sample_plain_rows(q38bm_rt::Qwen38BmRuntime &rt, const BmGlobalDesc &gd, uint32_t B,
                           std::vector<int32_t> &out_toks) {
        Qwen38Top32 t32[TT_BM_MAX_BATCH];
        float lm[TT_BM_MAX_BATCH]{}, ls[TT_BM_MAX_BATCH]{};
        rt.read_top32_rows(B, t32, need_lse ? lm : nullptr, need_lse ? ls : nullptr, gd.top32_dram_addr);
        const bool dev_pen = use_pres || use_rep;
        for (uint32_t u = 0u; u < B; ++u) {
            const q38::LsePair lse{need_lse && ls[u] > 0.0f, lm[u], ls[u]};
            const q38::FilteredDist d = samplers[u].build_dist(t32[u], lse, dev_pen);
            const int32_t tk = samplers[u].sample_dist(d);
            out_toks[u] = tk;
            observe_accepted(rt, gd, u, tk);
        }
        flush_masks(rt, gd);
    }

    // Run K host-sampled MTP draft steps (`K=1` per device launch, exact device penalties + speculative prefix!).
    void run_sampled_draft(q38bm_rt::Qwen38BmRuntime &rt, const BmGlobalDesc &gd, uint32_t B, uint32_t K,
                           uint32_t prev_rows, const uint32_t *user_pos, const uint32_t *h_row,
                           const std::vector<int32_t> &cur_tok, bool kv_bfp4, std::vector<int32_t> &draft_toks,
                           q38::FilteredDist q_draft[TT_BM_MAX_BATCH][TT_BM_MAX_MTP_K]) {
        draft_toks.assign(size_t(B) * K, 0);
        std::vector<int32_t> step_in = cur_tok;
        const bool dev_pen = use_pres || use_rep;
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
            dcmd.flags = (kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u);
            fill_cmd_penalties(dcmd, true);
            for (uint32_t u = 0u; u < B; ++u) {
                dcmd.user_slot[u] = u;
                dcmd.user_pos[u] = (user_pos[u] - 1u) + j;
                dcmd.user_rb_slot[u] = (j == 0u) ? h_row[u] : u;
                dcmd.token_ids[u] = step_in[u];
                dcmd.spec_pen_cnt[u] = j;
                for (uint32_t p = 0u; p < j; ++p) {
                    dcmd.spec_pen_toks[u][p] = draft_toks[u * K + p];
                }
            }
            BmStatus dst{};
            rt.run_cmd_fast(dcmd, dst, [](uint32_t) {}, 30.0);
            rt.read_top32_rows(B, t32, need_lse ? lm : nullptr, need_lse ? ls : nullptr, gd.top32_dram_addr);
            for (uint32_t u = 0u; u < B; ++u) {
                const q38::LsePair lse{need_lse && ls[u] > 0.0f, lm[u], ls[u]};
                q_draft[u][j] = samplers[u].build_dist(t32[u], lse, dev_pen, draft_toks.data() + u * K, int(j));
                const int32_t dt = samplers[u].sample_dist(q_draft[u][j]);
                draft_toks[u * K + j] = dt;
                step_in[u] = dt;
            }
        }
    }

    // Exact Leviathan/Chen rejection sampling + residual resampling across all B users & K drafts!
    void verify_and_accept_mtp(q38bm_rt::Qwen38BmRuntime &rt, const BmGlobalDesc &gd, uint32_t B, uint32_t K,
                               const std::vector<int32_t> &draft_toks,
                               const q38::FilteredDist q_draft[TT_BM_MAX_BATCH][TT_BM_MAX_MTP_K], uint32_t *matched_out,
                               std::vector<int32_t> &final_tok_out) {
        const uint32_t R_u = K + 1u;
        const uint32_t rows = B * R_u;
        Qwen38Top32 t32[TT_BM_MAX_ROWS];
        float lm[TT_BM_MAX_ROWS]{}, ls[TT_BM_MAX_ROWS]{};
        rt.read_top32_rows(rows, t32, need_lse ? lm : nullptr, need_lse ? ls : nullptr, gd.top32_dram_addr);
        const bool dev_pen = use_pres || use_rep;
        for (uint32_t u = 0u; u < B; ++u) {
            uint32_t m = 0u;
            int32_t emit_final = 0;
            bool rejected = false;
            for (uint32_t j = 0u; j < K; ++j) {
                const uint32_t r = u * R_u + j;
                const q38::LsePair lse{need_lse && ls[r] > 0.0f, lm[r], ls[r]};
                const q38::FilteredDist pt =
                    samplers[u].build_dist(t32[r], lse, dev_pen, draft_toks.data() + u * K, int(j));
                int32_t corr = 0;
                if (samplers[u].verify_speculative_step(pt, q_draft[u][j], draft_toks[u * K + j], corr)) {
                    ++m;
                } else {
                    emit_final = corr;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                const uint32_t r = u * R_u + K;
                const q38::LsePair lse{need_lse && ls[r] > 0.0f, lm[r], ls[r]};
                const q38::FilteredDist pb =
                    samplers[u].build_dist(t32[r], lse, dev_pen, draft_toks.data() + u * K, int(K));
                emit_final = samplers[u].sample_dist(pb);
            }
            matched_out[u] = m;
            final_tok_out[u] = emit_final;
            for (uint32_t k = 0u; k < m; ++k) {
                observe_accepted(rt, gd, u, draft_toks[u * K + k]);
            }
            observe_accepted(rt, gd, u, emit_final);
        }
        flush_masks(rt, gd);
    }
};

} // namespace q38bm_dev
