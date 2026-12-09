// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Continuous-batching decode step router (`step_active`, `step_track1_decode`, `step_bm_batch`)
// for `UnifiedEngine`: Track 1 B=1 (`213 t/s`), Track 2/4 B=1 MTP-4 (`360 t/s`), and B=2..8 MTP-3/4 (`900+ t/s`)!
#pragma once

#include <algorithm>
#include <cstring>

namespace q38srv {

inline void UnifiedEngine::step_track1_decode(ActiveSlot &s) {
    ensure_image(q38uni::ActiveImage::decode);
    if (s.pending_prompt_save) {
        save_slot_snapshot(0u, s.has_handoff_hres);
        s.pending_prompt_save = false;
    }
    const bool need_ld = (l1_gdn_slot_ != 0) || s.pending_dec_load_state;
    s.pending_dec_load_state = false;

    const bool in_pf = (s.pos < s.prefill_end);
    const bool do_head = (!in_pf) || (s.pos + 1u == s.prefill_end);
    const auto &sp = s.req.sampler;
    const bool greedy = sp.is_greedy_exact();
    const bool up = (sp.presence_penalty != 0.0f);
    const bool ur = (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f);
    const bool lse = sp.needs_full_vocab_lse();

    const bool gram_on = do_head && s.grammar.active();
    const bool gram_overlap = gram_on && md_.dec_ple.enabled;
    if (gram_on && !gram_overlap) gram_.stage_dec_mask(rt_, md_, s.grammar);

    const int32_t tk = in_pf ? s.req.prompt_tokens[s.pos] : s.cur_tok;
    DecCmd cmd{};
    cmd.op = TT_DEC_OP_FORWARD_FULL;
    cmd.pos = s.pos;
    cmd.layer_end = TT_Q38_LAYERS;
    cmd.token_id = tk;
    cmd.flags = (need_ld ? TT_DEC_FLAG_LOAD_STATE : 0u) |
                (md_.dec_ple.enabled ? (TT_DEC_FLAG_RUN_PLE | TT_DEC_FLAG_PLE_ASYNC) : 0u) |
                (do_head ? TT_DEC_FLAG_COMPUTE_HEAD : 0u) | (opts_.kv_bfp4 ? TT_DEC_FLAG_KV_BFP4 : 0u) |
                ((do_head && !greedy) ? TT_DEC_FLAG_NEED_TOP32 : 0u) |
                ((do_head && up) ? TT_DEC_FLAG_PEN_PRESENCE : 0u) |
                ((do_head && ur) ? TT_DEC_FLAG_PEN_REPETITION : 0u) |
                ((do_head && lse) ? TT_DEC_FLAG_NEED_LSE : 0u) |
                (gram_on ? TT_DEC_FLAG_GRAMMAR_MASK : 0u);
    cmd.arg0 = q38_f32_to_u32(sp.presence_penalty);
    cmd.arg1 = q38_f32_to_u32(sp.repetition_penalty);
    cmd.arg2 = q38_f32_to_u32(ur ? (1.0f / sp.repetition_penalty) : 1.0f);
    cmd.arg3 = q38_f32_to_u32(lse ? (1.0f / sp.temperature) : 1.0f);

    DecStatus st{};
    rt_.run_dec_cmd_fast(cmd, st, [&](uint32_t seq) {
        if (do_head) samp_.flush_masks(rt_, md_); // Overlapped before PLE_SEQ_ADDR -> visible before LM Head!
        if (gram_overlap) gram_.stage_dec_mask(rt_, md_, s.grammar); // Overlapped behind Layer 0 before PLE_SEQ_ADDR!
        if (md_.dec_ple.enabled) {
            uint16_t pv[TT_Q38_DIM];
            fast_ple_.lookup_seq(&tk, 1u, s.ple_prev, pv);
            rt_.session().write_root_l1(0u, TT_DEC_L1_PLE_EMB_ADDR, pv, TT_Q38_DIM * sizeof(uint16_t));
            rt_.session().write_root_l1_u32(0u, TT_DEC_L1_PLE_SEQ_ADDR, seq);
        }
    }, 30.0);
    l1_gdn_slot_ = 0;
    on_decode_step_done(1u);
    ++s.pos;
    s.has_handoff_hres = false;
    if (!do_head) return;

    int32_t next_tok = st.top1_tok;
    if (greedy) {
        samp_.slot_sampler(0u).observe(next_tok);
    } else {
        const q38::LsePair lp{lse && st.lse_s > 0.0f, st.lse_m, st.lse_s};
        const auto fd = samp_.slot_sampler(0u).build_dist(st.top32, lp, up, nullptr, 0, int(ur));
        next_tok = samp_.slot_sampler(0u).sample_dist(fd);
        samp_.observe_token(rt_, md_, 0u, next_tok);
    }
    if (s.grammar.active()) gram_.advance(s.grammar, next_tok);
    if (!in_pf) ++s.decode_rounds;
    s.cur_tok = next_tok;
    if (in_pf && pcache_.enabled() && s.prefill_end >= 16u) save_slot_snapshot(0u, false);
    emit_token(s, next_tok);
    if (s.finished) finalize_slot_output(s);
}

inline void UnifiedEngine::step_bm_batch(const uint32_t *aslots, uint32_t B) {
    ensure_image(q38uni::ActiveImage::batch_mtp);
    const bool use_l1 = (B == 1u) && rt_.is_silicon();
    const uint32_t l1_fl = use_l1 ? TT_BM_FLAG_L1_GDN : 0u;
    const uint32_t kv_fl = opts_.kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u;

    for (uint32_t i = 0u; i < B; ++i) {
        const uint32_t u = aslots[i];
        if (slots_[u].pending_prompt_save) {
            save_slot_snapshot(u, slots_[u].has_handoff_hres);
            slots_[u].pending_prompt_save = false;
        }
    }

    // Reconcile L1 GDN (B=1) vs CONV_B8 (B>=2) ownership cleanly (Audit B-C2: flush H_res BEFORE loading L1 GDN!).
    if (use_l1) {
        const uint32_t u = aslots[0];
        if (l1_gdn_slot_ != int(u)) {
            if (l1_gdn_slot_ >= 0 || b8_conv_live_ != 0u || bm_prev_rows_ > 0u) flush_all_l1_to_dram(true);
            if (!slots_[u].pending_bm_load_state) {
                Q38CacheCopyDesc cc = make_cc_base(u, 0u);
                cc.mode = TT_Q38_CC_MODE_SYNC_L1; cc.flags = TT_Q38_CC_FLAG_LOAD_L1;
                rt_.run_cache_copy(cc, nullptr, 0u, true);
                l1_gdn_slot_ = int(u);
            }
        }
    } else {
        if (l1_gdn_slot_ >= 0) {
            Q38CacheCopyDesc cc = make_cc_base(uint32_t(l1_gdn_slot_), 0u);
            cc.mode = TT_Q38_CC_MODE_SYNC_L1; cc.flags = TT_Q38_CC_FLAG_FLUSH_L1;
            rt_.run_cache_copy(cc, nullptr, 0u, true);
            l1_gdn_slot_ = -1;
        }
        for (uint32_t i = 0u; i < B; ++i) {
            const uint32_t u = aslots[i];
            if (!(b8_conv_live_ & (1u << u))) {
                Q38CacheCopyDesc cc = make_cc_base(u, 0u);
                cc.mode = TT_Q38_CC_MODE_SYNC_L1; cc.flags = TT_Q38_CC_FLAG_LOAD_L1 | TT_Q38_CC_FLAG_SYNC_B8_CONV;
                rt_.run_cache_copy(cc, nullptr, 0u, false);
                b8_conv_live_ |= uint8_t(1u << u);
            }
        }
    }

    const BatchPenaltyMode pm = samp_.analyze_batch(aslots, B);
    const uint32_t K = (opts_.mtp_k > 0u) ? std::min<uint32_t>(opts_.mtp_k, (TT_BM_MAX_ROWS / B) - 1u) : 0u;
    bool any_pf = false, any_gram = false;
    bool all_hres = (K > 0u);
    for (uint32_t i = 0u; i < B; ++i) {
        const auto &s = slots_[aslots[i]];
        if (s.grammar.active()) any_gram = true;
        if (s.pos < s.prefill_end) { any_pf = true; all_hres = false; }
        if (!s.mtp_hres_valid) {
            if (!(B == 1u && s.pending_bm_load_state && !pm.any_non_greedy && !s.grammar.active() &&
                  s.has_handoff_hres && !any_pf))
                all_hres = false;
        }
        if (s.pos + K + 1u >= opts_.max_seq_len) all_hres = false; // Near context limit -> plain B x 1!
    }

    uint64_t ple_sp[TT_BM_MAX_BATCH][2]{};
    for (uint32_t i = 0u; i < B; ++i) {
        ple_sp[i][0] = slots_[aslots[i]].ple_prev[0];
        ple_sp[i][1] = slots_[aslots[i]].ple_prev[1];
    }

    if (K == 0u || !all_hres) {
        // Audit B-H1: Flush any live MTP H_res or pending Track-3 handoff_hres to Layer-48 MTP before FORWARD_FULL!
        if (opts_.mtp_k > 0u && bm_prev_rows_ > 0u) {
            uint32_t ms[TT_BM_MAX_BATCH]{}, mn = 0u;
            for (uint32_t i = 0u; i < B; ++i) {
                const auto &s = slots_[aslots[i]];
                if (s.mtp_hres_valid && s.pos > 0u) ms[mn++] = aslots[i];
            }
            if (mn > 0u) {
                BmCmd mpc{};
                mpc.op = TT_BM_OP_MTP_PREFILL; mpc.rows = mn; mpc.batch_size = mn; mpc.rows_per_u = 1u;
                mpc.arg0 = bm_prev_rows_; mpc.flags = kv_fl;
                for (uint32_t j = 0u; j < mn; ++j) {
                    const auto &s = slots_[ms[j]];
                    mpc.user_slot[j] = ms[j]; mpc.user_pos[j] = s.pos - 1u;
                    mpc.user_rb_slot[j] = s.h_row; mpc.token_ids[j] = s.cur_tok;
                }
                BmStatus mst{};
                rt_.run_bm_cmd_fast(mpc, mst, [](uint32_t) {}, 30.0);
            }
            for (uint32_t i = 0u; i < B; ++i) slots_[aslots[i]].mtp_hres_valid = false;
            bm_prev_rows_ = 0u;
        }
        if (opts_.mtp_k > 0u) {
            for (uint32_t i = 0u; i < B; ++i) {
                auto &s = slots_[aslots[i]];
                if (s.pending_bm_load_state && s.has_handoff_hres && s.pos > 0u && s.pos >= s.prefill_end) {
                    BmCmd dc{};
                    dc.op = TT_BM_OP_MTP_DRAFT; dc.rows = 1u; dc.batch_size = 1u; dc.rows_per_u = 1u;
                    dc.layer_end = TT_Q38_LAYERS; dc.arg0 = 1u; dc.arg1 = 1u;
                    dc.arg2 = md_.pool.handoff_hres_base + aslots[i] * 10240u;
                    dc.flags = TT_BM_FLAG_LOAD_STATE | (use_l1 ? TT_BM_FLAG_L1_GDN : 0u) | kv_fl;
                    dc.user_slot[0] = aslots[i]; dc.user_pos[0] = s.pos - 1u; dc.user_rb_slot[0] = 0u;
                    dc.token_ids[0] = s.cur_tok;
                    BmStatus dst{};
                    rt_.run_bm_cmd_fast(dc, dst, [](uint32_t) {}, 30.0);
                    s.pending_bm_load_state = false;
                    if (use_l1) l1_gdn_slot_ = int(aslots[i]);
                }
            }
        }
        // Plain B x 1 iteration step: co-executes in-flight short prefills & active decodes in ONE batched launch!
        bool in_pf[TT_BM_MAX_BATCH]{}, need_samp[TT_BM_MAX_BATCH]{};
        bool any_head = false;
        int32_t in_toks[TT_BM_MAX_BATCH]{};
        for (uint32_t i = 0u; i < B; ++i) {
            const auto &s = slots_[aslots[i]];
            in_pf[i] = (s.pos < s.prefill_end);
            need_samp[i] = (!in_pf[i]) || (s.pos + 1u == s.prefill_end);
            if (need_samp[i]) any_head = true;
            in_toks[i] = in_pf[i] ? s.req.prompt_tokens[s.pos] : s.cur_tok;
        }
        if (any_head) samp_.flush_masks(rt_, md_); // Audit B-M6: flush any deferred Track 1 penalty mask writes!
        BmCmd cmd{};
        cmd.op = TT_BM_OP_FORWARD_FULL;
        cmd.rows = B; cmd.batch_size = B; cmd.rows_per_u = 1u; cmd.layer_end = TT_Q38_LAYERS;
        const bool ld0 = (B == 1u && slots_[aslots[0]].pending_bm_load_state);
        if (ld0) {
            cmd.arg2 = md_.pool.handoff_hres_base + aslots[0] * 10240u;
            slots_[aslots[0]].pending_bm_load_state = false;
            if (use_l1) l1_gdn_slot_ = int(aslots[0]);
        }
        cmd.flags = (ld0 ? TT_BM_FLAG_LOAD_STATE : 0u) |
                    (md_.bm_ple.enabled ? (TT_BM_FLAG_RUN_PLE | TT_BM_FLAG_PLE_ASYNC) : 0u) |
                    (any_head ? TT_BM_FLAG_COMPUTE_HEAD : 0u) | l1_fl | kv_fl;
        if (any_head) {
            samp_.apply_bm_cmd_flags(cmd, pm, true);
            if (any_gram) {
                const q38gram::GrammarState *rg[TT_BM_MAX_BATCH]{};
                for (uint32_t i = 0u; i < B; ++i)
                    if (need_samp[i] && slots_[aslots[i]].grammar.active()) rg[i] = &slots_[aslots[i]].grammar;
                cmd.grammar_row_mask = gram_.stage_bm_masks(rt_, md_, rg, B);
                if (cmd.grammar_row_mask != 0u) cmd.flags |= TT_BM_FLAG_GRAMMAR_MASK;
            }
        }
        for (uint32_t i = 0u; i < B; ++i) {
            cmd.user_slot[i] = aslots[i];
            cmd.user_pos[i] = slots_[aslots[i]].pos;
            cmd.token_ids[i] = in_toks[i];
        }
        BmStatus st{};
        rt_.run_bm_cmd_fast(cmd, st, [&](uint32_t seq) {
            if (md_.bm_ple.enabled) {
                fast_ple_.lookup_batch(in_toks, B, 1u, ple_sp, true, ple_flat_.data());
                q38bm_dev::pack_ple_tiled_rows(ple_flat_, B, ple_tiled_);
                rt_.session().write_root_l1(0u, TT_BM_L1_PLE_EMB_ADDR, ple_tiled_.data(), ple_tiled_.size() * 2u);
                rt_.session().write_root_l1_u32(0u, TT_BM_L1_PLE_SEQ_ADDR, seq);
            }
        }, 30.0);
        int32_t out_toks[TT_BM_MAX_BATCH]{};
        if (any_head) samp_.sample_bm_plain_rows(rt_, md_, aslots, B, pm, st, out_toks, need_samp);
        bool still_pf = false;
        for (uint32_t i = 0u; i < B; ++i) {
            auto &s = slots_[aslots[i]];
            s.ple_prev[0] = ple_sp[i][0]; s.ple_prev[1] = ple_sp[i][1];
            ++s.pos; s.h_row = i; s.pending_bm_load_state = false; s.has_handoff_hres = false;
            if (need_samp[i]) {
                s.cur_tok = out_toks[i];
                if (!in_pf[i]) ++s.decode_rounds;
                if (s.grammar.active()) gram_.advance(s.grammar, out_toks[i]);
            }
            if (s.pos < s.prefill_end) still_pf = true;
        }
        if (opts_.mtp_k > 0u && still_pf) {
            BmCmd mpc{};
            mpc.op = TT_BM_OP_MTP_PREFILL; mpc.rows = B; mpc.batch_size = B; mpc.rows_per_u = 1u;
            mpc.arg0 = B; mpc.flags = kv_fl;
            for (uint32_t i = 0u; i < B; ++i) {
                const auto &s = slots_[aslots[i]];
                mpc.user_slot[i] = aslots[i]; mpc.user_pos[i] = s.pos - 1u; mpc.user_rb_slot[i] = i;
                mpc.token_ids[i] = (s.pos < s.prefill_end) ? s.req.prompt_tokens[s.pos] : s.cur_tok;
            }
            BmStatus mst{};
            rt_.run_bm_cmd_fast(mpc, mst, [](uint32_t) {}, 30.0);
            bm_prev_rows_ = 0u;
            for (uint32_t i = 0u; i < B; ++i) slots_[aslots[i]].mtp_hres_valid = false;
        } else {
            bm_prev_rows_ = B;
            for (uint32_t i = 0u; i < B; ++i) slots_[aslots[i]].mtp_hres_valid = (opts_.mtp_k > 0u);
        }
        for (uint32_t i = 0u; i < B; ++i) {
            auto &s = slots_[aslots[i]];
            if (in_pf[i] && s.pos == s.prefill_end && pcache_.enabled() && s.prefill_end >= 16u)
                save_slot_snapshot(aslots[i], false);
            if (need_samp[i]) {
                emit_token(s, out_toks[i]);
                if (s.finished) finalize_slot_output(s);
            }
        }
        on_decode_step_done(B);
        return;
    }

    // Full B x (K + 1) MTP Speculative Round with exact Track 4 Leviathan/Chen rejection sampling!
    const uint32_t R_u = K + 1u, rows = B * R_u;
    uint32_t upos[TT_BM_MAX_BATCH]{}, hrow[TT_BM_MAX_BATCH]{};
    int32_t ctok[TT_BM_MAX_BATCH]{}, dtok[TT_BM_MAX_BATCH * TT_BM_MAX_MTP_K]{}, vtok[TT_BM_MAX_ROWS]{};
    q38::FilteredDist q_draft[TT_BM_MAX_BATCH][TT_BM_MAX_MTP_K]{};
    for (uint32_t i = 0u; i < B; ++i) {
        const auto &s = slots_[aslots[i]];
        upos[i] = s.pos; hrow[i] = s.h_row; ctok[i] = s.cur_tok;
    }

    q38gram::GrammarState verify_g[TT_BM_MAX_ROWS];
    if (!pm.any_non_greedy && !any_gram) {
        const bool ld0 = (B == 1u && slots_[aslots[0]].pending_bm_load_state);
        BmCmd dcmd{};
        dcmd.op = TT_BM_OP_MTP_DRAFT; dcmd.rows = B; dcmd.batch_size = B; dcmd.rows_per_u = 1u;
        dcmd.arg0 = K; dcmd.arg1 = ld0 ? 1u : bm_prev_rows_;
        if (ld0) {
            dcmd.arg2 = md_.pool.handoff_hres_base + aslots[0] * 10240u;
            dcmd.layer_end = TT_Q38_LAYERS;
            slots_[aslots[0]].pending_bm_load_state = false;
            if (use_l1) l1_gdn_slot_ = int(aslots[0]);
            hrow[0] = 0u;
        }
        dcmd.flags = (ld0 ? (TT_BM_FLAG_LOAD_STATE | l1_fl) : 0u) | kv_fl;
        for (uint32_t i = 0u; i < B; ++i) {
            dcmd.user_slot[i] = aslots[i]; dcmd.user_pos[i] = upos[i] - 1u;
            dcmd.user_rb_slot[i] = hrow[i]; dcmd.token_ids[i] = ctok[i];
        }
        BmStatus dst{};
        rt_.run_bm_cmd_fast(dcmd, dst, [](uint32_t) {}, 30.0);
        for (uint32_t i = 0u; i < B * K; ++i) dtok[i] = dst.top1_tok[i];
    } else if (!any_gram) {
        samp_.run_bm_sampled_draft(rt_, md_, aslots, B, K, bm_prev_rows_, upos, hrow, ctok, opts_.kv_bfp4, pm, dtok,
                                   q_draft);
    } else {
        // Speculative grammar-constrained MTP draft: step K=1 at a time, cloning & advancing each constrained user's FSM!
        q38gram::GrammarState spec_g[TT_BM_MAX_BATCH];
        int32_t step_in[TT_BM_MAX_BATCH]{};
        for (uint32_t i = 0u; i < B; ++i) {
            step_in[i] = ctok[i];
            if (slots_[aslots[i]].grammar.active()) spec_g[i] = slots_[aslots[i]].grammar;
        }
        Qwen38Top32 t32[TT_BM_MAX_BATCH];
        float lm[TT_BM_MAX_BATCH]{}, ls[TT_BM_MAX_BATCH]{};
        for (uint32_t j = 0u; j < K; ++j) {
            const q38gram::GrammarState *dg[TT_BM_MAX_BATCH]{};
            for (uint32_t i = 0u; i < B; ++i) {
                if (spec_g[i].active()) {
                    verify_g[i * R_u + j] = spec_g[i];
                    dg[i] = &spec_g[i];
                }
            }
            BmCmd dcmd{};
            dcmd.op = TT_BM_OP_MTP_DRAFT; dcmd.rows = B; dcmd.batch_size = B; dcmd.rows_per_u = 1u;
            dcmd.arg0 = 1u; dcmd.arg1 = (j == 0u) ? bm_prev_rows_ : B; dcmd.arg3 = j;
            dcmd.flags = kv_fl;
            samp_.apply_bm_cmd_flags(dcmd, pm, true);
            const bool d_hyb = (rt_.num_chips() == 4u && md_.bm_gd.lm_head_strips == 3880u && !pm.dev_pres &&
                                !pm.dev_rep && md_.bm_gd.lm_head_draft_bfp8_addr != 0u &&
                                md_.bm_gd.lm_head_draft_addr != 0u);
            dcmd.grammar_row_mask = gram_.stage_bm_masks(rt_, md_, dg, B, d_hyb);
            if (dcmd.grammar_row_mask != 0u) dcmd.flags |= TT_BM_FLAG_GRAMMAR_MASK;
            for (uint32_t i = 0u; i < B; ++i) {
                dcmd.user_slot[i] = aslots[i]; dcmd.user_pos[i] = (upos[i] - 1u) + j;
                dcmd.user_rb_slot[i] = (j == 0u) ? hrow[i] : i; dcmd.token_ids[i] = step_in[i];
                dcmd.spec_pen_cnt[i] = j;
                for (uint32_t p = 0u; p < j; ++p) dcmd.spec_pen_toks[i][p] = dtok[i * K + p];
            }
            BmStatus dst{};
            rt_.run_bm_cmd_fast(dcmd, dst, [](uint32_t) {}, 30.0);
            if (pm.any_non_greedy)
                rt_.read_bm_top32_rows(B, t32, pm.dev_lse ? lm : nullptr, pm.dev_lse ? ls : nullptr,
                                       md_.bm_gd.top32_dram_addr);
            for (uint32_t i = 0u; i < B; ++i) {
                int32_t dt = dst.top1_tok[i];
                if (pm.any_non_greedy) {
                    const uint32_t u = aslots[i];
                    const q38::LsePair lse{pm.dev_lse && ls[i] > 0.0f, lm[i], ls[i]};
                    q_draft[i][j] = samp_.slot_sampler(u).build_dist(t32[i], lse, pm.dev_pres, dtok + i * K, int(j),
                                                                     int(pm.dev_rep));
                    dt = samp_.slot_sampler(u).sample_dist(q_draft[i][j]);
                }
                dtok[i * K + j] = dt;
                step_in[i] = dt;
                if (spec_g[i].active()) gram_.advance(spec_g[i], dt);
            }
        }
        for (uint32_t i = 0u; i < B; ++i)
            if (spec_g[i].active()) verify_g[i * R_u + K] = std::move(spec_g[i]);
    }

    BmCmd vc{};
    vc.op = TT_BM_OP_FORWARD_FULL; vc.rows = rows; vc.batch_size = B; vc.rows_per_u = R_u; vc.layer_end = TT_Q38_LAYERS;
    vc.flags = (md_.bm_ple.enabled ? (TT_BM_FLAG_RUN_PLE | TT_BM_FLAG_PLE_ASYNC) : 0u) | TT_BM_FLAG_COMPUTE_HEAD |
               TT_BM_FLAG_SAVE_CKPT | l1_fl | kv_fl;
    samp_.apply_bm_cmd_flags(vc, pm, true);
    const q38gram::GrammarState *vg[TT_BM_MAX_ROWS]{};
    const bool v_gram_overlap = any_gram && (md_.bm_ple.enabled != 0u);
    if (any_gram) {
        uint32_t vrm = 0u;
        for (uint32_t r = 0u; r < rows; ++r) {
            if (verify_g[r].active()) {
                vg[r] = &verify_g[r];
                vrm |= (1u << r);
            }
        }
        vc.grammar_row_mask = vrm;
        if (vrm != 0u) vc.flags |= TT_BM_FLAG_GRAMMAR_MASK;
        if (!v_gram_overlap && vrm != 0u) (void)gram_.stage_bm_masks(rt_, md_, vg, rows);
    }
    for (uint32_t i = 0u; i < B; ++i) {
        vc.user_slot[i] = aslots[i]; vc.user_pos[i] = upos[i];
        vtok[i * R_u] = ctok[i]; vc.token_ids[i * R_u] = ctok[i];
        for (uint32_t k = 0u; k < K; ++k) {
            vtok[i * R_u + 1u + k] = dtok[i * K + k];
            vc.token_ids[i * R_u + 1u + k] = dtok[i * K + k];
        }
    }
    BmStatus vst{};
    rt_.run_bm_cmd_fast(vc, vst, [&](uint32_t seq) {
        if (md_.bm_ple.enabled) {
            fast_ple_.lookup_batch(vtok, B, R_u, ple_sp, false, ple_flat_.data());
            q38bm_dev::pack_ple_tiled_rows(ple_flat_, rows, ple_tiled_);
            rt_.session().write_root_l1(0u, TT_BM_L1_PLE_EMB_ADDR, ple_tiled_.data(), ple_tiled_.size() * 2u);
            if (v_gram_overlap && vc.grammar_row_mask != 0u) (void)gram_.stage_bm_masks(rt_, md_, vg, rows);
            rt_.session().write_root_l1_u32(0u, TT_BM_L1_PLE_SEQ_ADDR, seq);
        }
    }, 30.0);

    uint32_t matched[TT_BM_MAX_BATCH]{}, rb_mask = 0u, bonus_i[TT_BM_MAX_BATCH]{}, n_bonus = 0u;
    int32_t fin_tok[TT_BM_MAX_BATCH]{};
    samp_.verify_bm_mtp(rt_, md_, aslots, B, K, pm, vst, dtok, q_draft, matched, fin_tok);

    for (uint32_t i = 0u; i < B; ++i) {
        auto &s = slots_[aslots[i]];
        const uint32_t m = matched[i], acc = m + 1u;
        ++s.decode_rounds;
        s.drafts_offered += K;
        s.drafts_accepted += m;
        if (s.grammar.active()) {
            s.grammar = std::move(verify_g[i * R_u + m]);
            gram_.advance(s.grammar, fin_tok[i]);
        }
        if (md_.bm_ple.enabled)
            for (uint32_t r = 0u; r < acc; ++r) fast_ple_.advance_history(uint64_t(vtok[i * R_u + r]), s.ple_prev);
        for (uint32_t k = 0u; k < m && !s.finished; ++k) emit_token(s, dtok[i * K + k]);
        if (!s.finished) emit_token(s, fin_tok[i]);
        s.cur_tok = fin_tok[i];
        s.pos += acc;
        s.h_row = i * R_u + m;
        s.mtp_hres_valid = true;
        s.has_handoff_hres = false;
        if (acc < R_u) rb_mask |= (1u << i);
        else bonus_i[n_bonus++] = i;
    }
    bm_prev_rows_ = rows;

    if (rb_mask != 0u) {
        BmCmd rc{};
        rc.op = TT_BM_OP_ROLLBACK_CKPT; rc.rows = 1u; rc.batch_size = B; rc.rows_per_u = 1u;
        rc.layer_end = TT_Q38_LAYERS; rc.arg1 = rb_mask; rc.flags = l1_fl;
        for (uint32_t i = 0u; i < B; ++i) {
            rc.user_slot[i] = aslots[i];
            rc.user_rb_slot[i] = (rb_mask & (1u << i)) ? matched[i] : 0xFFFFFFFFu;
        }
        BmStatus rst{};
        rt_.run_bm_cmd_fast(rc, rst, [](uint32_t) {}, 30.0);
    }
    if (n_bonus > 0u) {
        BmCmd mpc{};
        mpc.op = TT_BM_OP_MTP_PREFILL; mpc.rows = n_bonus; mpc.batch_size = n_bonus; mpc.rows_per_u = 1u;
        mpc.arg0 = bm_prev_rows_; mpc.arg1 = B; mpc.flags = kv_fl;
        for (uint32_t i = 0u; i < B; ++i) {
            if (i < 4u) mpc.arg2 |= (slots_[aslots[i]].h_row & 0xFFu) << (i * 8u);
            else mpc.arg3 |= (slots_[aslots[i]].h_row & 0xFFu) << ((i - 4u) * 8u);
        }
        for (uint32_t bi = 0u; bi < n_bonus; ++bi) {
            const uint32_t i = bonus_i[bi];
            mpc.user_slot[bi] = aslots[i];
            mpc.user_pos[bi] = slots_[aslots[i]].pos - 2u;
            mpc.user_rb_slot[bi] = i * R_u + (K - 1u);
            mpc.token_ids[bi] = vtok[i * R_u + K];
        }
        BmStatus mst{};
        rt_.run_bm_cmd_fast(mpc, mst, [](uint32_t) {}, 30.0);
        bm_prev_rows_ = B;
        for (uint32_t i = 0u; i < B; ++i) slots_[aslots[i]].h_row = i;
    }
    on_decode_step_done(rows);
    for (uint32_t i = 0u; i < B; ++i)
        if (slots_[aslots[i]].finished) finalize_slot_output(slots_[aslots[i]]);
}

inline void UnifiedEngine::step_active() {
    uint32_t aslots[TT_BM_MAX_BATCH]{};
    uint32_t B = 0u;
    for (uint32_t u = 0u; u < opts_.max_users; ++u)
        if (slots_[u].active && !slots_[u].finished && !slots_[u].client_disconnected) aslots[B++] = u;
    if (B == 0u) return;
    ++total_waves_;
    if (B == 1u && opts_.mtp_k == 0u && aslots[0] == 0u) {
        step_track1_decode(slots_[0]);
    } else {
        step_bm_batch(aslots, B);
    }
}

} // namespace q38srv
