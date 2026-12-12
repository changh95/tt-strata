// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Execution operations for `UnifiedEngine`: Track 3 chunked prefill, Track 2/1 suffix prefill,
// slot admission with CoW PagedPrefixCache restore, Track 1 B=1 decode, and Track 2/4 continuous-batching MTP!
#pragma once

#include <algorithm>
#include <cstring>

namespace q38srv {

inline void UnifiedEngine::run_prefill_track3(ActiveSlot &s, uint32_t start_pos, uint32_t end_pos, bool compute_head,
                                              int32_t &out_top1) {
    if (opts_.kv_bfp4) throw std::runtime_error("Track 3 prefill does not support --kv-bfp4");
    const size_t nc = rt_.num_chips();
    const uint32_t C = 4096u, align_t = 256u;
    const bool async_ple = (md_.pf_ple.enabled != 0u);
    std::vector<uint32_t> chunk_toks;
    size_t cbs_ch_b[2]{0u, 0u};
    std::exception_ptr ple_exc;

    auto prep_ple_buf = [&](uint32_t buf_i, uint32_t p0, uint32_t vlen, uint32_t slen) {
        const uint32_t t_loc = slen / uint32_t(nc), sm = t_loc >> 6, cs = (sm + 7u) >> 3;
        const size_t ch_b = size_t(cs) * 40u * TT_MM_BF16_BLOCK_BYTES;
        cbs_ch_b[buf_i] = ch_b;
        uint8_t *cbs[4][8]{};
        for (size_t c = 0; c < nc; ++c)
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                auto &v = pf_ple_cbs_[buf_i][c][ch];
                if (v.size() < ch_b) v.resize(ch_b, 0u);
                cbs[c][ch] = v.data();
            }
        fast_ple_.lookup_seq_tiled(s.req.prompt_tokens.data() + p0, vlen, slen, nc, s.ple_prev, cbs);
    };

    // Declare thread & RAII JoinGuard STRICTLY AFTER all captured locals so unwind joins before destruction!
    std::thread ple_th;
    struct JoinGuard {
        std::thread &t;
        ~JoinGuard() { if (t.joinable()) t.join(); }
    } jg{ple_th};

    // Hide chunk 0's host PLE lookup completely behind `ensure_image(prefill)` (~26 ms) + token upload!
    uint32_t cur_buf = 0u;
    bool cur_ready = false;
    if (async_ple && start_pos < end_pos) {
        const uint32_t vl0 = std::min(C, end_pos - start_pos);
        const uint32_t sl0 = std::max(align_t, ((vl0 + align_t - 1u) / align_t) * align_t);
        ple_th = std::thread([&, vl0, sl0]() {
            try { prep_ple_buf(0u, start_pos, vl0, sl0); }
            catch (...) { ple_exc = std::current_exception(); }
        });
        cur_ready = true;
    }
    ensure_image(q38uni::ActiveImage::prefill);
    q38uni::bind_pf_slot(rt_, md_, s.uslot);

    const bool use_ple_alt = async_ple && (md_.pf_sc.ple_emb_addr_alt != 0u);
    bool cur_uploaded = false;
    auto upload_ple_buf = [&](uint32_t buf_i, uint32_t dst_addr, uint32_t signal_seq) {
        const size_t ch_b = cbs_ch_b[buf_i];
        std::exception_ptr up_exc[4];
        auto upload_chip = [&](size_t c) {
            try {
                for (uint32_t ch = 0u; ch < 8u; ++ch)
                    rt_.session().write_dram(c, ch, dst_addr, pf_ple_cbs_[buf_i][c][ch].data(), ch_b);
                uint32_t dummy = 0u;
                for (uint32_t ch = 0u; ch < 8u; ++ch)
                    rt_.session().read_dram(c, ch, dst_addr + uint32_t(ch_b - 4u), &dummy, 4u);
                if (signal_seq != 0u)
                    rt_.session().write_root_l1_u32(c, TT_PF_L1_PLE_READY_ADDR, signal_seq);
            } catch (...) {
                up_exc[c] = std::current_exception();
            }
        };
        if (nc > 1u && rt_.is_silicon()) {
            std::thread up_th[4];
            struct UpJoin {
                std::thread *arr;
                size_t n;
                ~UpJoin() { for (size_t i = 0; i < n; ++i) if (arr[i].joinable()) arr[i].join(); }
            } ujg{up_th, nc};
            for (size_t c = 0; c < nc; ++c) up_th[c] = std::thread(upload_chip, c);
        } else {
            for (size_t c = 0; c < nc; ++c) upload_chip(c);
        }
        for (size_t c = 0; c < nc; ++c) if (up_exc[c]) std::rethrow_exception(up_exc[c]);
    };

    std::vector<PfStatus> st;
    for (uint32_t p0 = start_pos; p0 < end_pos;) {
        const uint32_t vlen = std::min(C, end_pos - p0);
        const uint32_t slen = std::max(align_t, ((vlen + align_t - 1u) / align_t) * align_t);
        const bool is_last = (p0 + vlen == end_pos);
        const bool has_next = (p0 + vlen < s.req.prompt_tokens.size());
        const bool this_alt = use_ple_alt && (cur_buf == 1u);
        const uint32_t dst_ple_addr = this_alt ? md_.pf_sc.ple_emb_addr_alt : md_.pf_sc.ple_emb_addr;
        chunk_toks.assign(slen + 16u, 0u);
        for (uint32_t i = 0u; i < vlen; ++i) chunk_toks[i] = uint32_t(s.req.prompt_tokens[p0 + i]);
        if (has_next) chunk_toks[vlen] = uint32_t(s.req.prompt_tokens[p0 + vlen]);
        for (size_t c = 0; c < nc; ++c) {
            rt_.session().write_dram(c, 0u, md_.pf_sc.tokens_dram_addr, chunk_toks.data(), chunk_toks.size() * 4u);
            uint32_t dummy = 0u;
            rt_.session().read_dram(c, 0u, md_.pf_sc.tokens_dram_addr + uint32_t((chunk_toks.size() - 1u) * 4u),
                                    &dummy, 4u);
        }
        PfCmd cmd{};
        cmd.op = TT_PF_OP_FORWARD_CHUNK;
        cmd.pos0 = p0;
        cmd.seq_len = slen;
        cmd.valid_len = vlen;
        cmd.layer_start = 0u;
        cmd.layer_end = TT_Q38_LAYERS;
        cmd.arg0 = s.uslot & 7u;
        cmd.flags = ((p0 == 0u) ? TT_PF_FLAG_RESET_STATE : 0u) |
                    (async_ple ? (TT_PF_FLAG_RUN_PLE | (cur_uploaded ? 0u : TT_PF_FLAG_PLE_ASYNC) |
                                  (this_alt ? TT_PF_FLAG_PLE_ALT : 0u))
                               : 0u) |
                    ((is_last && compute_head) ? TT_PF_FLAG_COMPUTE_HEAD : 0u) |
                    ((opts_.mtp_k > 0u) ? (TT_PF_FLAG_MTP_PREFILL | (has_next ? TT_PF_FLAG_MTP_HAS_NEXT : 0u)) : 0u);
        const uint32_t seq = rt_.start_pf_cmd(cmd);
        try {
            if (async_ple) {
                if (!cur_uploaded) {
                    if (ple_th.joinable()) ple_th.join();
                    if (ple_exc) std::rethrow_exception(ple_exc);
                    if (!cur_ready) prep_ple_buf(cur_buf, p0, vlen, slen);
                    upload_ple_buf(cur_buf, dst_ple_addr, seq);
                }
                if (!is_last) {
                    const uint32_t np0 = p0 + vlen, nvl = std::min(C, end_pos - np0);
                    const uint32_t nsl = std::max(align_t, ((nvl + align_t - 1u) / align_t) * align_t);
                    const uint32_t nbuf = cur_buf ^ 1u;
                    if (use_ple_alt) {
                        // Prepare AND upload NEXT chunk's PLE directly into the alternate GDDR6 slot while THIS chunk
                        // runs Layers 1..47 (~245 ms free -> 0.00 ms PLE stall on Chunk 1..N!).
                        prep_ple_buf(nbuf, np0, nvl, nsl);
                        upload_ple_buf(nbuf, (nbuf == 1u) ? md_.pf_sc.ple_emb_addr_alt : md_.pf_sc.ple_emb_addr, 0u);
                        cur_buf = nbuf;
                        cur_ready = true;
                        cur_uploaded = true;
                    } else {
                        ple_th = std::thread([&, nbuf, np0, nvl, nsl]() {
                            try { prep_ple_buf(nbuf, np0, nvl, nsl); }
                            catch (...) { ple_exc = std::current_exception(); }
                        });
                        cur_buf = nbuf;
                        cur_ready = true;
                        cur_uploaded = false;
                    }
                }
            }
            rt_.wait_pf_cmd(seq, cmd.op, st, 60.0);
        } catch (...) {
            if (ple_th.joinable()) ple_th.join();
            rt_.reset_after_fault();
            l1_gdn_slot_ = -1;
            b8_conv_live_ = 0u;
            bm_prev_rows_ = 0u;
            throw;
        }
        if (is_last && compute_head) {
            out_top1 = st[0].top1_tok;
            rt_.session().apply_dvfs(0u, false);
        }
        on_prefill_chunk_done(is_last);
        p0 += vlen;
        prefill_chunk_slot = s.uslot;
        if (on_prefill_chunk) on_prefill_chunk(p0);
    }
    s.pos = end_pos;
    s.has_handoff_hres = true;
}

inline void UnifiedEngine::run_prefill_track3_packed(ActiveSlot *segs[4], uint32_t n_segs, uint32_t pos0,
                                                     uint32_t seg_len) {
    if (opts_.kv_bfp4) throw std::runtime_error("Track 3 packed prefill does not support --kv-bfp4");
    const size_t nc = rt_.num_chips();
    const uint32_t slen = n_segs * seg_len;
    if ((n_segs != 2u && n_segs != 4u) || nc < n_segs || (nc % n_segs) != 0u || (pos0 & 63u) != 0u ||
        (slen & 255u) != 0u || slen < 256u || slen > 4096u) {
        throw std::runtime_error("run_prefill_track3_packed: invalid packing geometry");
    }
    for (uint32_t u = 0u; u < n_segs; ++u) {
        if (!segs[u] || size_t(pos0) + size_t(seg_len) >= segs[u]->req.prompt_tokens.size()) {
            throw std::runtime_error("run_prefill_track3_packed: segment bounds exceed prompt");
        }
    }
    const bool async_ple = (md_.pf_ple.enabled != 0u);
    const uint32_t t_loc = slen / uint32_t(nc), sm = t_loc >> 6, cs = (sm + 7u) >> 3;
    const size_t ch_b = size_t(cs) * 40u * TT_MM_BF16_BLOCK_BYTES;
    std::exception_ptr ple_exc;

    std::thread ple_th;
    struct JoinGuard {
        std::thread &t;
        ~JoinGuard() { if (t.joinable()) t.join(); }
    } jg{ple_th};

    if (async_ple) {
        ple_th = std::thread([&]() {
            try {
                uint8_t *cbs[4][8]{};
                for (size_t c = 0; c < nc; ++c)
                    for (uint32_t ch = 0u; ch < 8u; ++ch) {
                        auto &v = pf_ple_cbs_[0][c][ch];
                        if (v.size() < ch_b) v.resize(ch_b, 0u);
                        cbs[c][ch] = v.data();
                    }
                const int32_t *stoks[4]{};
                uint64_t sprev[4][2]{};
                for (uint32_t u = 0u; u < n_segs; ++u) {
                    stoks[u] = segs[u]->req.prompt_tokens.data() + pos0;
                    sprev[u][0] = segs[u]->ple_prev[0];
                    sprev[u][1] = segs[u]->ple_prev[1];
                }
                fast_ple_.lookup_packed_tiled(stoks, n_segs, seg_len, nc, sprev, cbs);
                for (uint32_t u = 0u; u < n_segs; ++u) {
                    segs[u]->ple_prev[0] = sprev[u][0];
                    segs[u]->ple_prev[1] = sprev[u][1];
                }
            } catch (...) {
                ple_exc = std::current_exception();
            }
        });
    }

    ensure_image(q38uni::ActiveImage::prefill);
    q38uni::bind_pf_slot(rt_, md_, 0u);

    std::vector<uint32_t> chunk_toks(slen + 16u, 0u);
    for (uint32_t u = 0u; u < n_segs; ++u)
        for (uint32_t i = 0u; i < seg_len; ++i)
            chunk_toks[u * seg_len + i] = uint32_t(segs[u]->req.prompt_tokens[pos0 + i]);
    for (size_t c = 0; c < nc; ++c) {
        rt_.session().write_dram(c, 0u, md_.pf_sc.tokens_dram_addr, chunk_toks.data(), chunk_toks.size() * 4u);
        uint32_t dummy = 0u;
        rt_.session().read_dram(c, 0u, md_.pf_sc.tokens_dram_addr + uint32_t((chunk_toks.size() - 1u) * 4u),
                                &dummy, 4u);
    }
    PfCmd cmd{};
    cmd.op = TT_PF_OP_FORWARD_CHUNK;
    cmd.pos0 = pos0;
    cmd.seq_len = slen;
    cmd.valid_len = slen;
    cmd.layer_start = 0u;
    cmd.layer_end = TT_Q38_LAYERS;
    cmd.n_segs = n_segs;
    for (uint32_t u = 0u; u < n_segs; ++u) {
        cmd.seg_uslot[u] = segs[u]->uslot;
        cmd.seg_next_tok[u] = uint32_t(segs[u]->req.prompt_tokens[pos0 + seg_len]);
    }
    cmd.flags = ((pos0 == 0u) ? TT_PF_FLAG_RESET_STATE : 0u) |
                (async_ple ? (TT_PF_FLAG_RUN_PLE | TT_PF_FLAG_PLE_ASYNC) : 0u) |
                ((opts_.mtp_k > 0u) ? (TT_PF_FLAG_MTP_PREFILL | TT_PF_FLAG_MTP_HAS_NEXT) : 0u);
    const uint32_t seq = rt_.start_pf_cmd(cmd);
    std::vector<PfStatus> st;
    try {
        if (async_ple) {
            if (ple_th.joinable()) ple_th.join();
            if (ple_exc) std::rethrow_exception(ple_exc);
            std::exception_ptr up_exc[4];
            auto upload_chip_ple = [&](size_t c) {
                try {
                    for (uint32_t ch = 0u; ch < 8u; ++ch)
                        rt_.session().write_dram(c, ch, md_.pf_sc.ple_emb_addr, pf_ple_cbs_[0][c][ch].data(), ch_b);
                    uint32_t dummy = 0u;
                    for (uint32_t ch = 0u; ch < 8u; ++ch)
                        rt_.session().read_dram(c, ch, md_.pf_sc.ple_emb_addr + uint32_t(ch_b - 4u), &dummy, 4u);
                    rt_.session().write_root_l1_u32(c, TT_PF_L1_PLE_READY_ADDR, seq);
                } catch (...) {
                    up_exc[c] = std::current_exception();
                }
            };
            if (nc > 1u && rt_.is_silicon()) {
                std::thread up_th[4];
                struct UpJoin {
                    std::thread *arr;
                    size_t n;
                    ~UpJoin() { for (size_t i = 0; i < n; ++i) if (arr[i].joinable()) arr[i].join(); }
                } ujg{up_th, nc};
                for (size_t c = 0; c < nc; ++c) up_th[c] = std::thread(upload_chip_ple, c);
            } else {
                for (size_t c = 0; c < nc; ++c) upload_chip_ple(c);
            }
            for (size_t c = 0; c < nc; ++c) if (up_exc[c]) std::rethrow_exception(up_exc[c]);
        }
        rt_.wait_pf_cmd(seq, cmd.op, st, 60.0);
        on_prefill_chunk_done(true);
    } catch (...) {
        if (ple_th.joinable()) ple_th.join();
        rt_.reset_after_fault();
        l1_gdn_slot_ = -1;
        b8_conv_live_ = 0u;
        bm_prev_rows_ = 0u;
        throw;
    }
    for (uint32_t u = 0u; u < n_segs; ++u) {
        segs[u]->pos = pos0 + seg_len;
        segs[u]->has_handoff_hres = true;
    }
}

inline void UnifiedEngine::run_suffix_bm(ActiveSlot &s, uint32_t start_pos, uint32_t end_pos, bool compute_head,
                                         int32_t &out_tok) {
    const uint32_t u = s.uslot;
    const bool solo = (active_count() <= 1u);
    const bool use_l1 = solo && rt_.is_silicon();
    if (!solo && l1_gdn_slot_ >= 0) flush_all_l1_to_dram(true);
    else if (!solo) {
        // Flush any live MTP H_res of existing users before overwriting LEAD_HRES during suffix prefill!
        if (opts_.mtp_k > 0u && bm_prev_rows_ > 0u) {
            uint32_t mslots[TT_BM_MAX_BATCH]{}, n = 0u;
            for (uint32_t v = 0u; v < opts_.max_users; ++v)
                if (v != u && slots_[v].active && slots_[v].mtp_hres_valid && !slots_[v].finished && slots_[v].pos > 0u)
                    mslots[n++] = v;
            if (n > 0u) {
                BmCmd mpc{};
                mpc.op = TT_BM_OP_MTP_PREFILL; mpc.rows = n; mpc.batch_size = n; mpc.rows_per_u = 1u;
                mpc.arg0 = bm_prev_rows_; mpc.flags = opts_.kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u;
                for (uint32_t i = 0u; i < n; ++i) {
                    const auto &sv = slots_[mslots[i]];
                    mpc.user_slot[i] = mslots[i]; mpc.user_pos[i] = sv.pos - 1u;
                    mpc.user_rb_slot[i] = sv.h_row; mpc.token_ids[i] = sv.cur_tok;
                }
                BmStatus mst{};
                rt_.run_bm_cmd_fast(mpc, mst, [](uint32_t) {}, 30.0);
            }
            for (auto &sv : slots_) sv.mtp_hres_valid = false;
            bm_prev_rows_ = 0u;
        }
    }
    bool need_load_l1 = false;
    if (use_l1 && l1_gdn_slot_ != int(u)) {
        if (l1_gdn_slot_ >= 0) flush_all_l1_to_dram(false);
        need_load_l1 = true;
    } else if (!use_l1 && !(b8_conv_live_ & (1u << u))) {
        Q38CacheCopyDesc cc = make_cc_base(u, 0u);
        cc.mode = TT_Q38_CC_MODE_SYNC_L1; cc.flags = TT_Q38_CC_FLAG_LOAD_L1 | TT_Q38_CC_FLAG_SYNC_B8_CONV;
        rt_.run_cache_copy(cc, nullptr, 0u, false);
        b8_conv_live_ |= uint8_t(1u << u);
    }

    auto find_img_emb = [&](uint32_t p) -> const uint16_t * {
        for (const auto &im : s.req.images) {
            const size_t n = im.emb_bf16.size() / TT_Q38_DIM;
            if (p >= im.start_pos && p < im.start_pos + n) return im.emb_bf16.data() + (p - im.start_pos) * TT_Q38_DIM;
        }
        return nullptr;
    };

    const uint32_t l1_fl = use_l1 ? TT_BM_FLAG_L1_GDN : 0u;
    const uint32_t kv_fl = opts_.kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u;
    uint64_t sp[1][2] = {{s.ple_prev[0], s.ple_prev[1]}};
    const BatchPenaltyMode pm = samp_.analyze_batch(&u, 1u);

    const bool fast_final_ru = (!compute_head) || (s.req.sampler.is_greedy_exact() && !s.grammar.active());
    uint32_t last_ru = 1u;
    for (uint32_t p = start_pos; p < end_pos;) {
        const uint16_t *img_emb = find_img_emb(p);
        uint32_t R_u = 1u;
        const bool is_final = (p + 1u == end_pos);
        if (!img_emb && !is_final) {
            const uint32_t rem = fast_final_ru ? (end_pos - p) : ((end_pos - 1u) - p);
            R_u = std::min<uint32_t>(5u, rem);
            for (uint32_t r = 0u; r < R_u; ++r) {
                if (find_img_emb(p + r) != nullptr) { R_u = r; break; }
            }
            if (R_u == 0u) R_u = 1u;
        }
        const bool do_head = (p + R_u == end_pos) && compute_head;
        last_ru = R_u;
        BmCmd cmd{};
        cmd.op = TT_BM_OP_FORWARD_FULL;
        cmd.rows = R_u; cmd.batch_size = 1u; cmd.rows_per_u = R_u; cmd.layer_end = TT_Q38_LAYERS;
        cmd.user_slot[0] = u; cmd.user_pos[0] = p;
        for (uint32_t r = 0u; r < R_u; ++r) cmd.token_ids[r] = s.req.prompt_tokens[p + r];
        cmd.flags = (need_load_l1 ? TT_BM_FLAG_LOAD_STATE : 0u) |
                    (md_.bm_ple.enabled ? (TT_BM_FLAG_RUN_PLE | TT_BM_FLAG_PLE_ASYNC) : 0u) |
                    (do_head ? TT_BM_FLAG_COMPUTE_HEAD : 0u) | (img_emb ? TT_BM_FLAG_HOST_EMBED : 0u) | l1_fl | kv_fl;
        if (need_load_l1) { need_load_l1 = false; l1_gdn_slot_ = int(u); }
        if (do_head) {
            samp_.apply_bm_cmd_flags(cmd, pm, true);
            if (s.grammar.active()) {
                const q38gram::GrammarState *gp = &s.grammar;
                cmd.grammar_row_mask = gram_.stage_bm_masks(rt_, md_, &gp, 1u);
                if (cmd.grammar_row_mask != 0u) cmd.flags |= TT_BM_FLAG_GRAMMAR_MASK;
            }
        }
        if (img_emb) {
            for (size_t c = 0; c < rt_.num_chips(); ++c)
                rt_.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, img_emb, TT_Q38_DIM * sizeof(uint16_t));
        }
        BmStatus st{};
        const int32_t *tptr = s.req.prompt_tokens.data() + p;
        rt_.run_bm_cmd_fast(cmd, st, [&](uint32_t seq) {
            if (md_.bm_ple.enabled) {
                fast_ple_.lookup_batch(tptr, 1u, R_u, sp, true, ple_flat_.data());
                q38bm_dev::pack_ple_tiled_rows(ple_flat_, R_u, ple_tiled_);
                rt_.session().write_root_l1(0u, TT_BM_L1_PLE_EMB_ADDR, ple_tiled_.data(), ple_tiled_.size() * 2u);
                rt_.session().write_root_l1_u32(0u, TT_BM_L1_PLE_SEQ_ADDR, seq);
            }
        }, 30.0);
        if (opts_.mtp_k > 0u) {
            const uint32_t n_mtp = (p + R_u < end_pos) ? R_u : (R_u - 1u);
            if (n_mtp > 0u) {
                BmCmd mpc{};
                mpc.op = TT_BM_OP_MTP_PREFILL; mpc.rows = n_mtp; mpc.batch_size = 1u; mpc.rows_per_u = n_mtp;
                mpc.arg0 = R_u; mpc.flags = kv_fl; mpc.user_slot[0] = u; mpc.user_pos[0] = p;
                for (uint32_t r = 0u; r < n_mtp; ++r) {
                    mpc.user_rb_slot[r] = r;
                    mpc.token_ids[r] = s.req.prompt_tokens[p + r + 1u];
                }
                if (p + R_u == end_pos) {
                    mpc.arg1 = 1u;
                    mpc.arg2 = R_u - 1u;
                }
                BmStatus mst{};
                rt_.run_bm_cmd_fast(mpc, mst, [](uint32_t) {}, 30.0);
            }
        }
        if (do_head) {
            int32_t tok0 = st.top1_tok[R_u - 1u];
            if (R_u == 1u) samp_.sample_bm_plain_rows(rt_, md_, &u, 1u, pm, st, &tok0);
            else samp_.slot_sampler(u).observe(tok0);
            if (s.grammar.active()) gram_.advance(s.grammar, tok0);
            out_tok = tok0;
        }
        on_decode_step_done(R_u);
        p += R_u;
    }
    s.ple_prev[0] = sp[0][0];
    s.ple_prev[1] = sp[0][1];
    s.pos = end_pos;
    s.h_row = 0u;
    s.has_handoff_hres = false;
    s.mtp_hres_valid = (opts_.mtp_k > 0u);
    if (s.mtp_hres_valid) bm_prev_rows_ = (last_ru > 1u) ? 1u : 1u;
}

inline void UnifiedEngine::admit_request(uint32_t u, ParsedRequest &&req) {
    ActiveSlot &s = slots_[u];
    s = ActiveSlot{};
    s.active = true;
    s.uslot = u;
    s.req = std::move(req);
    s.cid = (s.req.is_chat ? "chatcmpl-" : "cmpl-") + std::to_string(s.req.req_id);
    s.full_tokens = s.req.prompt_tokens;
    if (s.req.grammar_prog) s.grammar = q38gram::GrammarState::make_initial(s.req.grammar_prog);
    samp_.reset_slot(rt_, md_, u, s.req.sampler, s.req.prompt_tokens);

    const uint32_t plen = uint32_t(s.req.prompt_tokens.size());
    size_t matched = 0u;
    int hit = -1;
    if (pcache_.enabled() && plen > 1u) {
        restore_prefix_from_host(s.req); // tt-strata Q-L C2-1
        // `allow_exact = false` requires matched < plen so >= 1 suffix token runs to produce logits for token 0!
        hit = pcache_.find_longest_prefix(s.req.prompt_tokens, s.req.media_keys, s.req.cache_key, matched, false);
    }

    const bool solo = (active_count() == 1u);
    const bool use_dec_only = (solo && opts_.mtp_k == 0u && u == 0u && s.req.images.empty());
    const uint32_t suffix_len = plen - uint32_t(matched);
    const bool suffix_has_img = std::any_of(s.req.images.begin(), s.req.images.end(), [&](const ImageEmbedSpan &im) {
        return im.start_pos + im.emb_bf16.size() / TT_Q38_DIM > matched;
    });
    const uint32_t pf_thresh = (opts_.mtp_k > 0u) ? 64u : 128u;
    const bool use_track3 = (!opts_.kv_bfp4 && !suffix_has_img && suffix_len >= pf_thresh);

    // Audit C1/C2: Before writing CONV_B8 or running cache copy/MTP draft while another slot is active in batch_mtp,
    // flush any live solo L1_GDN state (0x12A000..0x168000 overlaps CONV_B8 0x14D000..0x168000!) & live MTP H_res!
    if (!solo && rt_.active_image() == q38uni::ActiveImage::batch_mtp && (l1_gdn_slot_ >= 0 || bm_prev_rows_ > 0u)) {
        flush_all_l1_to_dram(true);
    }

    if (hit >= 0 && matched > 0u) {
        const auto &ent = pcache_.entry(size_t(hit));
        s.cached_prefix_tokens = matched;
        s.ple_prev[0] = ent.ple_prev[0];
        s.ple_prev[1] = ent.ple_prev[1];
        s.has_handoff_hres = ent.has_hres;
        if (rt_.active_image() == q38uni::ActiveImage::prefill ||
            (rt_.active_image() == q38uni::ActiveImage::decode && !use_dec_only)) {
            ensure_image(use_dec_only ? q38uni::ActiveImage::decode : q38uni::ActiveImage::batch_mtp);
        }
        Q38CacheCopyDesc cc = make_cc_base(u, uint32_t(hit));
        cc.mode = TT_Q38_CC_MODE_RESTORE;
        cc.flags = (ent.has_hres ? TT_Q38_CC_FLAG_COPY_HRES : 0u);
        bool bm_l1 = false;
        if (!use_track3) {
            if (rt_.active_image() == q38uni::ActiveImage::decode) {
                cc.flags |= TT_Q38_CC_FLAG_LOAD_L1;
                l1_gdn_slot_ = 0;
            } else if (rt_.active_image() == q38uni::ActiveImage::batch_mtp) {
                if (solo && rt_.is_silicon()) {
                    if (l1_gdn_slot_ >= 0 && l1_gdn_slot_ != int(u)) flush_all_l1_to_dram(false);
                    cc.flags |= TT_Q38_CC_FLAG_LOAD_L1;
                    bm_l1 = true;
                    l1_gdn_slot_ = int(u);
                } else {
                    cc.flags |= TT_Q38_CC_FLAG_LOAD_L1 | TT_Q38_CC_FLAG_SYNC_B8_CONV;
                    b8_conv_live_ |= uint8_t(1u << u);
                }
            }
        }
        cc.num_copy_pages = uint32_t(ent.kv_pages.size());
        cc.prefix_len = uint32_t(matched);
        rt_.run_cache_copy(cc, ent.kv_pages.data(), ent.kv_pages.size(), bm_l1);
        // Fill exact boundary position `matched - 1` in Layer-48 MTP QSA KV using restored `handoff_hres` (0.5 ms)!
        if (opts_.mtp_k > 0u && ent.has_hres && rt_.active_image() == q38uni::ActiveImage::batch_mtp) {
            BmCmd dc{};
            dc.op = TT_BM_OP_MTP_DRAFT; dc.rows = 1u; dc.batch_size = 1u; dc.rows_per_u = 1u;
            dc.layer_end = TT_Q38_LAYERS; dc.arg0 = 1u; dc.arg1 = 1u;
            dc.arg2 = md_.pool.handoff_hres_base + u * 10240u;
            dc.flags = TT_BM_FLAG_LOAD_STATE | (bm_l1 ? TT_BM_FLAG_L1_GDN : 0u) |
                       (opts_.kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u);
            dc.user_slot[0] = u; dc.user_pos[0] = uint32_t(matched - 1u); dc.user_rb_slot[0] = 0u;
            dc.token_ids[0] = s.req.prompt_tokens[matched];
            BmStatus dst{};
            rt_.run_bm_cmd_fast(dc, dst, [](uint32_t) {}, 30.0);
        }
    } else if (!use_track3) {
        ensure_image(use_dec_only ? q38uni::ActiveImage::decode : q38uni::ActiveImage::batch_mtp);
        Q38CacheCopyDesc cc = make_cc_base(u, 0u);
        cc.mode = TT_Q38_CC_MODE_ZERO_SLOT;
        bool bm_l1 = false;
        if (rt_.active_image() == q38uni::ActiveImage::decode) {
            cc.flags = TT_Q38_CC_FLAG_LOAD_L1;
            l1_gdn_slot_ = 0;
        } else if (solo && rt_.is_silicon()) {
            cc.flags = TT_Q38_CC_FLAG_LOAD_L1;
            bm_l1 = true;
            l1_gdn_slot_ = int(u);
        } else {
            cc.flags = TT_Q38_CC_FLAG_LOAD_L1 | TT_Q38_CC_FLAG_SYNC_B8_CONV;
            b8_conv_live_ |= uint8_t(1u << u);
        }
        rt_.run_cache_copy(cc, nullptr, 0u, bm_l1);
    }

    s.pos = uint32_t(matched);
    s.prefill_end = plen;

    int32_t tok0 = 0;
    if (use_track3) {
        // tt-strata Q-L C3: while other users decode, read the suffix in segments of prefill_segment_ tokens (a multiple of the
        // 4096-token chunk, counted from the suffix's start, so the chunks are the ones one call would make; the state between calls is
        // in DRAM, as after a prefix restore) and let on_interleave run decode rounds for the others between them. The part left (more
        // than 4096 tokens) takes the path below unchanged, so the overhang rule and the head see the same remainder.
        uint32_t t3_start = uint32_t(matched);
        if (prefill_segment_ > 0u && on_interleave && !solo) {
            bool others = false;
            for (uint32_t v = 0u; v < opts_.max_users; ++v)
                if (v != u && slots_[v].active && !slots_[v].finished && !slots_[v].client_disconnected) others = true;
            // Full segments while more than a segment + 4096 is left, then 4096-token ones down to the last (4096, 8192] tokens,
            // so no read between two of the others' rounds is longer than one segment (queue302: a 12,288-token tail at 127K).
            while (others && plen - t3_start > 8192u) {
                const uint32_t seg = (plen - t3_start > prefill_segment_ + 4096u) ? prefill_segment_ : 4096u;
                const auto ts = std::chrono::steady_clock::now();
                int32_t unused = 0;
                run_prefill_track3(s, t3_start, t3_start + seg, false, unused);
                t3_start += seg;
                const auto ti = std::chrono::steady_clock::now();
                on_interleave(u);
                const auto te = std::chrono::steady_clock::now();
                std::printf("[serve] interleave: u=%u read %u..%u in %.1f ms, the others' rounds %.1f ms\n", u,
                            t3_start - seg, t3_start, std::chrono::duration<double, std::milli>(ti - ts).count(),
                            std::chrono::duration<double, std::milli>(te - ti).count());
                std::fflush(stdout);
                others = false;
                for (uint32_t v = 0u; v < opts_.max_users; ++v)
                    if (v != u && slots_[v].active && !slots_[v].finished && !slots_[v].client_disconnected) others = true;
            }
        }
        const uint32_t t3_len = plen - t3_start;
        // Zero-waste overhang routing: for long prompts (>4096) with a tiny <=96-tok overhang past a 4096 boundary
        // (e.g. 8,213 = 4096+4096+21 or 32,790 = 8x4096+22), run exact 4096 chunks in Track 3 and route the small
        // overhang directly through R_u=5 batch_mtp (44 ms vs 121-152 ms Track 3 tail chunk, + 0 extra switch before tok 1!).
        const uint32_t overhang = (t3_len > 4096u) ? (t3_len % 4096u) : 0u;
        if (overhang > 0u && overhang <= 96u) {
            const uint32_t t3_end = plen - overhang;
            run_prefill_track3(s, t3_start, t3_end, false, tok0);
            if (use_dec_only && overhang <= 8u) {
                return; // Let Track 1 decode finish tiny <=8 tok tail directly!
            }
            ensure_image(q38uni::ActiveImage::batch_mtp);
            run_suffix_bm(s, t3_end, plen, true, tok0);
            s.cur_tok = tok0;
            s.pending_prompt_save = pcache_.enabled() && plen >= 16u;
            emit_token(s, tok0);
            if (s.finished) finalize_slot_output(s);
            return;
        }
        if (s.req.sampler.is_greedy_exact() && !s.grammar.active()) {
            run_prefill_track3(s, t3_start, plen, true, tok0);
            samp_.slot_sampler(u).observe(tok0);
            s.cur_tok = tok0;
            s.pending_prompt_save = pcache_.enabled();
            s.pending_dec_load_state = (opts_.mtp_k == 0u && u == 0u);
            s.pending_bm_load_state = (opts_.mtp_k > 0u);
            emit_token(s, tok0);
            if (s.finished) finalize_slot_output(s);
            return;
        }
        // Sampled (T>0 or penalties): Track 3 prefill [matched .. plen-1), then 1 iteration step for exact Top-32/LSE!
        run_prefill_track3(s, t3_start, plen - 1u, false, tok0);
        return;
    }

    if (suffix_has_img) {
        ensure_image(q38uni::ActiveImage::batch_mtp);
        run_suffix_bm(s, uint32_t(matched), plen, true, tok0);
        s.cur_tok = tok0;
        if (pcache_.enabled() && plen >= 16u) save_slot_snapshot(u, s.has_handoff_hres);
        emit_token(s, tok0);
        if (s.finished) finalize_slot_output(s);
        return;
    }

    // Short text suffix (< pf_thresh): defer to iteration-level continuous-batching `step_active()` so concurrent
    // arrivals prefill TOGETHER in batched `B x 1` steps alongside already-decoding users (zero serial stall!).
    // If existing users hold live MTP H_res, flush it once so the upcoming batched `B x 1` step stays gap-free.
    if (!solo && rt_.active_image() == q38uni::ActiveImage::batch_mtp && opts_.mtp_k > 0u && bm_prev_rows_ > 0u) {
        uint32_t mslots[TT_BM_MAX_BATCH]{}, n = 0u;
        for (uint32_t v = 0u; v < opts_.max_users; ++v)
            if (v != u && slots_[v].active && slots_[v].mtp_hres_valid && !slots_[v].finished && slots_[v].pos > 0u)
                mslots[n++] = v;
        if (n > 0u) {
            BmCmd mpc{};
            mpc.op = TT_BM_OP_MTP_PREFILL; mpc.rows = n; mpc.batch_size = n; mpc.rows_per_u = 1u;
            mpc.arg0 = bm_prev_rows_; mpc.flags = opts_.kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u;
            for (uint32_t i = 0u; i < n; ++i) {
                const auto &sv = slots_[mslots[i]];
                mpc.user_slot[i] = mslots[i]; mpc.user_pos[i] = sv.pos - 1u;
                mpc.user_rb_slot[i] = sv.h_row; mpc.token_ids[i] = sv.cur_tok;
            }
            BmStatus mst{};
            rt_.run_bm_cmd_fast(mpc, mst, [](uint32_t) {}, 30.0);
        }
        for (auto &sv : slots_) sv.mtp_hres_valid = false;
        bm_prev_rows_ = 0u;
    }
}

inline void UnifiedEngine::admit_batch(std::vector<std::pair<uint32_t, ParsedRequest>> &reqs) {
    if (reqs.empty()) return;
    if (reqs.size() == 1u) {
        admit_request(reqs[0].first, std::move(reqs[0].second));
        return;
    }
    if (rt_.active_image() == q38uni::ActiveImage::batch_mtp && (l1_gdn_slot_ >= 0 || bm_prev_rows_ > 0u)) {
        flush_all_l1_to_dram(true);
    }

    const uint32_t pf_thresh = (opts_.mtp_k > 0u) ? 64u : 128u;
    const size_t nc = rt_.num_chips();
    struct PrepItem {
        uint32_t u;
        int hit = -1;
        size_t matched = 0u;
        bool suffix_has_img = false;
        bool packed_done = false;
    };
    std::vector<PrepItem> items;
    items.reserve(reqs.size());
    // tt-strata Q-L C2-1: every host-RAM write-back first, so no lookup below can hold a slot a later write-back reuses.
    if (pcache_.enabled()) {
        for (auto &kv : reqs) restore_prefix_from_host(kv.second);
    }
    for (auto &kv : reqs) {
        const uint32_t u = kv.first;
        ActiveSlot &s = slots_[u];
        s = ActiveSlot{};
        s.active = true;
        s.uslot = u;
        s.req = std::move(kv.second);
        s.cid = (s.req.is_chat ? "chatcmpl-" : "cmpl-") + std::to_string(s.req.req_id);
        s.full_tokens = s.req.prompt_tokens;
        s.prefill_end = uint32_t(s.req.prompt_tokens.size());
        if (s.req.grammar_prog) s.grammar = q38gram::GrammarState::make_initial(s.req.grammar_prog);
        samp_.reset_slot(rt_, md_, u, s.req.sampler, s.req.prompt_tokens);

        PrepItem it{};
        it.u = u;
        if (pcache_.enabled() && s.prefill_end > 1u) {
            it.hit = pcache_.find_longest_prefix(s.req.prompt_tokens, s.req.media_keys, s.req.cache_key, it.matched,
                                                 false);
        }
        it.suffix_has_img = std::any_of(s.req.images.begin(), s.req.images.end(), [&](const ImageEmbedSpan &im) {
            return im.start_pos + im.emb_bf16.size() / TT_Q38_DIM > it.matched;
        });
        s.pos = uint32_t(it.matched);
        items.push_back(it);
    }

    // 1. Pack cold simultaneous arrivals into T<=4096 Track 3 waves (2x2048 -> continuation 4x64k / 2x128k!),
    //    amortizing 512-expert MoE AND shrinking every user's remaining tail to <= 64 tokens!
    if (!opts_.kv_bfp4 && nc == 4u) {
        std::vector<size_t> pack_cands;
        for (size_t i = 0; i < items.size(); ++i) {
            const auto &it = items[i];
            const uint32_t plen = slots_[it.u].prefill_end;
            if (it.hit >= 0 || it.matched > 0u || it.suffix_has_img) continue;
            if (plen >= 1025u && plen <= 4096u) pack_cands.push_back(i);
        }
        // Wave 1: 2x2048 for all cold prompts >= 2049, and 4x1024 for cold prompts 1025..2048.
        std::vector<size_t> p2k, p1k;
        for (size_t idx : pack_cands) {
            if (slots_[items[idx].u].prefill_end >= 2049u) p2k.push_back(idx);
            else p1k.push_back(idx);
        }
        for (size_t k = 0; k + 1u < p2k.size(); k += 2u) {
            ActiveSlot *segs[4] = {&slots_[items[p2k[k]].u], &slots_[items[p2k[k + 1u]].u], nullptr, nullptr};
            run_prefill_track3_packed(segs, 2u, 0u, 2048u);
            items[p2k[k]].packed_done = items[p2k[k + 1u]].packed_done = true;
        }
        for (size_t k = 0; k + 3u < p1k.size(); k += 4u) {
            ActiveSlot *segs[4] = {&slots_[items[p1k[k]].u], &slots_[items[p1k[k + 1u]].u],
                                   &slots_[items[p1k[k + 2u]].u], &slots_[items[p1k[k + 3u]].u]};
            run_prefill_track3_packed(segs, 4u, 0u, 1024u);
            for (size_t j = 0; j < 4u; ++j) items[p1k[k + j]].packed_done = true;
        }
        // Wave 2+: Packed continuation chunks (`pos0 > 0`) for any packed users sharing `pos0` with `rem >= 65`!
        bool progressed = true;
        while (progressed) {
            progressed = false;
            std::vector<size_t> rem_idxs;
            for (size_t i = 0; i < items.size(); ++i) {
                if (!items[i].packed_done) continue;
                const auto &s = slots_[items[i].u];
                if (s.prefill_end > s.pos + 64u) rem_idxs.push_back(i);
            }
            // Group by exact current `pos0` (e.g. all users at 2048 or 1024): pack quads (`4 x 64k`) then pairs (`2 x 128k`)!
            std::sort(rem_idxs.begin(), rem_idxs.end(), [&](size_t a, size_t b) {
                const uint32_t pa = slots_[items[a].u].pos, pb = slots_[items[b].u].pos;
                if (pa != pb) return pa < pb;
                return slots_[items[a].u].prefill_end > slots_[items[b].u].prefill_end;
            });
            for (size_t g0 = 0; g0 < rem_idxs.size();) {
                const uint32_t p0 = slots_[items[rem_idxs[g0]].u].pos;
                size_t g1 = g0;
                while (g1 < rem_idxs.size() && slots_[items[rem_idxs[g1]].u].pos == p0) ++g1;
                size_t k = g0;
                while (k + 3u < g1) {
                    uint32_t min_r = slots_[items[rem_idxs[k]].u].prefill_end - p0;
                    for (size_t j = 1; j < 4u; ++j)
                        min_r = std::min(min_r, slots_[items[rem_idxs[k + j]].u].prefill_end - p0);
                    const uint32_t sl = std::min<uint32_t>(1024u, ((min_r - 1u) / 64u) * 64u);
                    if (sl >= 64u) {
                        ActiveSlot *segs[4] = {&slots_[items[rem_idxs[k]].u], &slots_[items[rem_idxs[k + 1u]].u],
                                               &slots_[items[rem_idxs[k + 2u]].u], &slots_[items[rem_idxs[k + 3u]].u]};
                        run_prefill_track3_packed(segs, 4u, p0, sl);
                        progressed = true;
                        k += 4u;
                    } else {
                        break;
                    }
                }
                while (k + 1u < g1) {
                    const uint32_t r0 = slots_[items[rem_idxs[k]].u].prefill_end - p0;
                    const uint32_t r1 = slots_[items[rem_idxs[k + 1u]].u].prefill_end - p0;
                    const uint32_t sl = std::min<uint32_t>(2048u, ((std::min(r0, r1) - 1u) / 128u) * 128u);
                    if (sl >= 128u) {
                        ActiveSlot *segs[4] = {&slots_[items[rem_idxs[k]].u], &slots_[items[rem_idxs[k + 1u]].u],
                                               nullptr, nullptr};
                        run_prefill_track3_packed(segs, 2u, p0, sl);
                        progressed = true;
                        k += 2u;
                    } else {
                        break;
                    }
                }
                g0 = g1;
            }
        }
    }

    // 2a. Run any remaining solo Track-3 items FIRST (including heterogeneous packed-wave remainders >= pf_thresh!).
    //     Leave >= 1 token (`plen - leave`) so all admitted users stay aligned and emit token 0 TOGETHER!
    std::vector<bool> item_use_t3(items.size(), false);
    for (size_t i = 0; i < items.size(); ++i) {
        auto &it = items[i];
        ActiveSlot &s = slots_[it.u];
        const uint32_t plen = s.prefill_end;
        const uint32_t start_p = it.packed_done ? s.pos : uint32_t(it.matched);
        const uint32_t suffix_len = (plen > start_p) ? (plen - start_p) : 0u;
        const bool use_t3 = (!opts_.kv_bfp4 && !it.suffix_has_img && suffix_len >= pf_thresh);
        item_use_t3[i] = use_t3;
        if (!use_t3) continue;
        if (!it.packed_done && it.hit >= 0 && it.matched > 0u) {
            const auto &ent = pcache_.entry(size_t(it.hit));
            s.cached_prefix_tokens = it.matched;
            s.ple_prev[0] = ent.ple_prev[0];
            s.ple_prev[1] = ent.ple_prev[1];
            s.has_handoff_hres = ent.has_hres;
            ensure_image(q38uni::ActiveImage::batch_mtp);
            Q38CacheCopyDesc cc = make_cc_base(it.u, uint32_t(it.hit));
            cc.mode = TT_Q38_CC_MODE_RESTORE;
            cc.flags = (ent.has_hres ? TT_Q38_CC_FLAG_COPY_HRES : 0u);
            cc.num_copy_pages = uint32_t(ent.kv_pages.size());
            cc.prefix_len = uint32_t(it.matched);
            rt_.run_cache_copy(cc, ent.kv_pages.data(), ent.kv_pages.size(), false);
            if (opts_.mtp_k > 0u && ent.has_hres) {
                BmCmd dc{};
                dc.op = TT_BM_OP_MTP_DRAFT; dc.rows = 1u; dc.batch_size = 1u; dc.rows_per_u = 1u;
                dc.layer_end = TT_Q38_LAYERS; dc.arg0 = 1u; dc.arg1 = 1u;
                dc.arg2 = md_.pool.handoff_hres_base + it.u * 10240u;
                dc.flags = TT_BM_FLAG_LOAD_STATE | (opts_.kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u);
                dc.user_slot[0] = it.u; dc.user_pos[0] = uint32_t(it.matched - 1u); dc.user_rb_slot[0] = 0u;
                dc.token_ids[0] = s.req.prompt_tokens[it.matched];
                BmStatus dst{};
                rt_.run_bm_cmd_fast(dc, dst, [](uint32_t) {}, 30.0);
                s.has_handoff_hres = false;
            }
        }
        const uint32_t oh = (suffix_len > 4096u) ? (suffix_len % 4096u) : 0u;
        const uint32_t leave = (oh > 0u && oh <= 96u) ? oh : 1u;
        int32_t dummy_tok = 0;
        run_prefill_track3(s, start_p, plen - leave, false, dummy_tok);
    }

    // 2b. Switch ONCE to `batch_mtp`: Pass 1 does ALL cache restores + boundary MTP drafts + zero-slots BEFORE
    //     Pass 2 runs image `run_suffix_bm` (prevents Pass 1 boundary MTP_DRAFT from clobbering Pass 2 live H_res!).
    for (size_t i = 0; i < items.size(); ++i) {
        auto &it = items[i];
        if (it.packed_done || item_use_t3[i]) continue;
        ActiveSlot &s = slots_[it.u];
        ensure_image(q38uni::ActiveImage::batch_mtp);
        if (it.hit >= 0 && it.matched > 0u) {
            const auto &ent = pcache_.entry(size_t(it.hit));
            s.cached_prefix_tokens = it.matched;
            s.ple_prev[0] = ent.ple_prev[0];
            s.ple_prev[1] = ent.ple_prev[1];
            s.has_handoff_hres = ent.has_hres;
            Q38CacheCopyDesc cc = make_cc_base(it.u, uint32_t(it.hit));
            cc.mode = TT_Q38_CC_MODE_RESTORE;
            cc.flags = (ent.has_hres ? TT_Q38_CC_FLAG_COPY_HRES : 0u) | TT_Q38_CC_FLAG_LOAD_L1 |
                       TT_Q38_CC_FLAG_SYNC_B8_CONV;
            b8_conv_live_ |= uint8_t(1u << it.u);
            cc.num_copy_pages = uint32_t(ent.kv_pages.size());
            cc.prefix_len = uint32_t(it.matched);
            rt_.run_cache_copy(cc, ent.kv_pages.data(), ent.kv_pages.size(), false);
            if (opts_.mtp_k > 0u && ent.has_hres) {
                BmCmd dc{};
                dc.op = TT_BM_OP_MTP_DRAFT; dc.rows = 1u; dc.batch_size = 1u; dc.rows_per_u = 1u;
                dc.layer_end = TT_Q38_LAYERS; dc.arg0 = 1u; dc.arg1 = 1u;
                dc.arg2 = md_.pool.handoff_hres_base + it.u * 10240u;
                dc.flags = TT_BM_FLAG_LOAD_STATE | (opts_.kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u);
                dc.user_slot[0] = it.u; dc.user_pos[0] = uint32_t(it.matched - 1u); dc.user_rb_slot[0] = 0u;
                dc.token_ids[0] = s.req.prompt_tokens[it.matched];
                BmStatus dst{};
                rt_.run_bm_cmd_fast(dc, dst, [](uint32_t) {}, 30.0);
                s.has_handoff_hres = false;
            }
        } else {
            Q38CacheCopyDesc cc = make_cc_base(it.u, 0u);
            cc.mode = TT_Q38_CC_MODE_ZERO_SLOT;
            cc.flags = TT_Q38_CC_FLAG_LOAD_L1 | TT_Q38_CC_FLAG_SYNC_B8_CONV;
            b8_conv_live_ |= uint8_t(1u << it.u);
            rt_.run_cache_copy(cc, nullptr, 0u, false);
        }
    }
    for (size_t i = 0; i < items.size(); ++i) {
        auto &it = items[i];
        if (it.packed_done || item_use_t3[i] || !it.suffix_has_img) continue;
        ActiveSlot &s = slots_[it.u];
        const uint32_t plen = s.prefill_end;
        ensure_image(q38uni::ActiveImage::batch_mtp);
        int32_t tok0 = 0;
        run_suffix_bm(s, uint32_t(it.matched), plen, true, tok0);
        s.cur_tok = tok0;
        if (pcache_.enabled() && plen >= 16u) save_slot_snapshot(it.u, s.has_handoff_hres);
        emit_token(s, tok0);
        if (s.finished) finalize_slot_output(s);
    }
}

} // namespace q38srv

#include "qwen38_engine_decode.h"
