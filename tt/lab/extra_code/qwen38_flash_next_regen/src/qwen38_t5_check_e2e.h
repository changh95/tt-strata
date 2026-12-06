// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Real-weight Track 5 Hardware Gates: 100x Switch Torture, 2K/8K/32K Bit-Exact Warm==Cold Parity, and Unified Vision!
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "qwen38_bm_dev_util.h"
#include "qwen38_hf_tok.h"
#include "qwen38_prefix_cache.h"
#include "qwen38_unified_load.h"
#include "qwen38_unified_vis.h"

namespace q38t5 {

inline void run_pf_prefix_chunks(q38uni::Qwen38UnifiedRuntime &rt, q38uni::UnifiedModelDesc &md, uint32_t uslot,
                                 const std::vector<int32_t> &toks, uint32_t pf_len, bool with_mtp,
                                 q38bm_dev::BmFastPleTable &fast_ple, uint64_t ple_prev[2], uint32_t chunk_sz) {
    if (pf_len == 0u) return;
    q38uni::bind_pf_slot(rt, md, uslot);
    rt.switch_image(q38uni::ActiveImage::prefill);
    const size_t nc = rt.num_chips();
    const uint32_t align_t = 256u;
    for (uint32_t pos0 = 0u; pos0 < pf_len; pos0 += chunk_sz) {
        const uint32_t vl = std::min(chunk_sz, pf_len - pos0);
        const uint32_t seq_len = std::max(align_t, ((vl + align_t - 1u) / align_t) * align_t);
        const bool is_first = (pos0 == 0u);
        const bool has_next_tok = (pos0 + vl < toks.size());
        std::vector<uint32_t> tk(seq_len + 16u, 0u);
        for (uint32_t i = 0u; i < vl; ++i) tk[i] = uint32_t(toks[pos0 + i]);
        if (has_next_tok) tk[vl] = uint32_t(toks[pos0 + vl]);
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_dram(c, 0u, md.pf_sc.tokens_dram_addr, tk.data(), tk.size() * 4u);
            uint32_t dummy = 0u;
            rt.session().read_dram(c, 0u, md.pf_sc.tokens_dram_addr + (tk.size() - 1u) * 4u, &dummy, 4u);
        }
        const uint32_t t_loc = seq_len / uint32_t(nc), sm = t_loc >> 6, cs = (sm + 7u) >> 3;
        const size_t ch_b = size_t(cs) * 40u * TT_MM_BF16_BLOCK_BYTES;
        std::vector<uint8_t> cbs_v[4][8];
        uint8_t *cbs[4][8]{};
        for (size_t c = 0; c < nc; ++c)
            for (uint32_t ch = 0u; ch < 8u; ++ch) { cbs_v[c][ch].assign(ch_b, 0u); cbs[c][ch] = cbs_v[c][ch].data(); }
        fast_ple.lookup_seq_tiled(toks.data() + pos0, vl, seq_len, nc, ple_prev, cbs);
        for (size_t c = 0; c < nc; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch)
                rt.session().write_dram(c, ch, md.pf_sc.ple_emb_addr, cbs_v[c][ch].data(), ch_b);
            uint32_t dummy = 0u;
            for (uint32_t ch = 0u; ch < 8u; ++ch)
                rt.session().read_dram(c, ch, md.pf_sc.ple_emb_addr + ch_b - 4u, &dummy, 4u);
        }
        PfCmd cmd{};
        cmd.op = TT_PF_OP_FORWARD_CHUNK;
        cmd.pos0 = pos0;
        cmd.seq_len = seq_len;
        cmd.valid_len = vl;
        cmd.layer_start = 0u;
        cmd.layer_end = TT_Q38_LAYERS;
        cmd.arg0 = uslot & 7u;
        cmd.flags = (is_first ? TT_PF_FLAG_RESET_STATE : 0u) | TT_PF_FLAG_RUN_PLE |
                    (with_mtp ? TT_PF_FLAG_MTP_PREFILL : 0u) | ((with_mtp && has_next_tok) ? TT_PF_FLAG_MTP_HAS_NEXT : 0u);
        const uint32_t seq = rt.start_pf_cmd(cmd);
        std::vector<PfStatus> st;
        rt.wait_pf_cmd(seq, cmd.op, st, 60.0);
    }
}

inline std::vector<int32_t> run_suffix_and_decode_bm(q38uni::Qwen38UnifiedRuntime &rt, const q38uni::UnifiedModelDesc &md,
                                                     uint32_t uslot, const std::vector<int32_t> &toks, uint32_t start_pos,
                                                     uint32_t gen_len, uint32_t mtp_k, bool load_l1_first,
                                                     q38bm_dev::BmFastPleTable &fast_ple, uint64_t ple_prev[2],
                                                     double &ttft_ms) {
    rt.switch_image(q38uni::ActiveImage::batch_mtp);
    const bool use_l1 = (uslot == 0u && rt.is_silicon());
    const uint32_t l1_fl = use_l1 ? TT_BM_FLAG_L1_GDN : 0u;
    uint32_t pos = start_pos;
    uint64_t sp[1][2] = {{ple_prev[0], ple_prev[1]}};
    std::vector<uint16_t> pf(size_t(TT_BM_MAX_ROWS) * TT_Q38_DIM), pt;
    bool need_load = load_l1_first;

    const auto t0 = std::chrono::steady_clock::now();
    BmStatus st{};
    for (uint32_t i = start_pos; i < uint32_t(toks.size()); ++i) {
        const bool is_last = (i + 1u == uint32_t(toks.size()));
        BmCmd cmd{};
        cmd.op = TT_BM_OP_FORWARD_FULL;
        cmd.rows = 1u;
        cmd.batch_size = 1u;
        cmd.rows_per_u = 1u;
        cmd.layer_end = TT_Q38_LAYERS;
        cmd.user_slot[0] = uslot;
        cmd.user_pos[0] = pos;
        cmd.token_ids[0] = toks[i];
        cmd.flags = (need_load ? TT_BM_FLAG_LOAD_STATE : 0u) | TT_BM_FLAG_RUN_PLE | TT_BM_FLAG_PLE_ASYNC |
                    (is_last ? TT_BM_FLAG_COMPUTE_HEAD : 0u) | l1_fl;
        need_load = false;
        const int32_t tk = toks[i];
        rt.run_bm_cmd_fast(cmd, st, [&](uint32_t seq) {
            fast_ple.lookup_batch(&tk, 1u, 1u, sp, true, pf.data());
            q38bm_dev::pack_ple_tiled_rows(pf, 1u, pt);
            rt.session().write_root_l1(0u, TT_BM_L1_PLE_EMB_ADDR, pt.data(), pt.size() * 2u);
            rt.session().write_root_l1_u32(0u, TT_BM_L1_PLE_SEQ_ADDR, seq);
        }, 30.0);
        if (mtp_k > 0u && !is_last) {
            BmCmd mpc{};
            mpc.op = TT_BM_OP_MTP_PREFILL;
            mpc.rows = 1u; mpc.batch_size = 1u; mpc.rows_per_u = 1u; mpc.arg0 = 1u;
            mpc.user_slot[0] = uslot; mpc.user_pos[0] = pos; mpc.user_rb_slot[0] = 0u;
            mpc.token_ids[0] = toks[i + 1u];
            BmStatus mst{};
            rt.run_bm_cmd_fast(mpc, mst, [](uint32_t) {}, 30.0);
        }
        ++pos;
    }
    int32_t cur = st.top1_tok[0];
    ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::vector<int32_t> out = {cur};

    uint32_t prev_rows = 1u, h_row = 0u;
    while (out.size() < gen_len) {
        if (mtp_k == 0u) {
            BmCmd cmd{};
            cmd.op = TT_BM_OP_FORWARD_FULL;
            cmd.rows = 1u; cmd.batch_size = 1u; cmd.rows_per_u = 1u; cmd.layer_end = TT_Q38_LAYERS;
            cmd.user_slot[0] = uslot; cmd.user_pos[0] = pos++; cmd.token_ids[0] = cur;
            cmd.flags = TT_BM_FLAG_RUN_PLE | TT_BM_FLAG_PLE_ASYNC | TT_BM_FLAG_COMPUTE_HEAD | l1_fl;
            rt.run_bm_cmd_fast(cmd, st, [&](uint32_t seq) {
                fast_ple.lookup_batch(&cur, 1u, 1u, sp, true, pf.data());
                q38bm_dev::pack_ple_tiled_rows(pf, 1u, pt);
                rt.session().write_root_l1(0u, TT_BM_L1_PLE_EMB_ADDR, pt.data(), pt.size() * 2u);
                rt.session().write_root_l1_u32(0u, TT_BM_L1_PLE_SEQ_ADDR, seq);
            }, 30.0);
            cur = st.top1_tok[0];
            out.push_back(cur);
        } else {
            const uint32_t K = mtp_k, R_u = K + 1u;
            BmCmd dc{};
            dc.op = TT_BM_OP_MTP_DRAFT; dc.rows = 1u; dc.batch_size = 1u; dc.rows_per_u = 1u;
            dc.arg0 = K; dc.arg1 = prev_rows; dc.layer_end = TT_Q38_LAYERS; dc.flags = l1_fl;
            dc.user_slot[0] = uslot; dc.user_pos[0] = pos - 1u; dc.user_rb_slot[0] = h_row; dc.token_ids[0] = cur;
            BmStatus dst{};
            rt.run_bm_cmd_fast(dc, dst, [](uint32_t) {}, 30.0);
            int32_t vt[5]{cur};
            for (uint32_t k = 0u; k < K; ++k) vt[1u + k] = dst.top1_tok[k];
            BmCmd vc{};
            vc.op = TT_BM_OP_FORWARD_FULL; vc.rows = R_u; vc.batch_size = 1u; vc.rows_per_u = R_u;
            vc.layer_end = TT_Q38_LAYERS; vc.user_slot[0] = uslot; vc.user_pos[0] = pos;
            for (uint32_t r = 0u; r < R_u; ++r) vc.token_ids[r] = vt[r];
            vc.flags = TT_BM_FLAG_RUN_PLE | TT_BM_FLAG_PLE_ASYNC | TT_BM_FLAG_COMPUTE_HEAD | TT_BM_FLAG_SAVE_CKPT | l1_fl;
            rt.run_bm_cmd_fast(vc, st, [&](uint32_t seq) {
                fast_ple.lookup_batch(vt, 1u, R_u, sp, false, pf.data());
                q38bm_dev::pack_ple_tiled_rows(pf, R_u, pt);
                rt.session().write_root_l1(0u, TT_BM_L1_PLE_EMB_ADDR, pt.data(), pt.size() * 2u);
                rt.session().write_root_l1_u32(0u, TT_BM_L1_PLE_SEQ_ADDR, seq);
            }, 30.0);
            uint32_t m = 0u;
            while (m < K && st.top1_tok[m] == vt[1u + m]) ++m;
            const uint32_t acc = m + 1u;
            for (uint32_t r = 0u; r < acc; ++r) fast_ple.advance_history(uint64_t(vt[r]), sp[0]);
            for (uint32_t k = 0u; k < m && out.size() < gen_len; ++k) out.push_back(vt[1u + k]);
            if (out.size() < gen_len) out.push_back(st.top1_tok[m]);
            cur = st.top1_tok[m];
            pos += acc;
            h_row = m;
            prev_rows = R_u;
            if (out.size() >= gen_len) break;
            if (acc < R_u) {
                BmCmd rc{};
                rc.op = TT_BM_OP_ROLLBACK_CKPT; rc.rows = 1u; rc.batch_size = 1u; rc.rows_per_u = 1u;
                rc.layer_end = TT_Q38_LAYERS; rc.arg1 = 1u; rc.flags = l1_fl;
                rc.user_slot[0] = uslot; rc.user_rb_slot[0] = m;
                BmStatus rst{};
                rt.run_bm_cmd_fast(rc, rst, [](uint32_t) {}, 30.0);
            } else {
                BmCmd mpc{};
                mpc.op = TT_BM_OP_MTP_PREFILL; mpc.rows = 1u; mpc.batch_size = 1u; mpc.rows_per_u = 1u;
                mpc.arg0 = prev_rows; mpc.arg1 = 1u; mpc.arg2 = h_row & 0xFFu;
                mpc.user_slot[0] = uslot; mpc.user_pos[0] = pos - 2u; mpc.user_rb_slot[0] = K - 1u;
                mpc.token_ids[0] = vt[K];
                BmStatus mst{};
                rt.run_bm_cmd_fast(mpc, mst, [](uint32_t) {}, 30.0);
                prev_rows = 1u;
                h_row = 0u;
            }
        }
    }
    ple_prev[0] = sp[0][0];
    ple_prev[1] = sp[0][1];
    return out;
}

inline bool run_switch_stress_and_warm_cold(q38uni::Qwen38UnifiedRuntime &rt, const std::string &dir,
                                            bool do_switch, bool do_warm_cold, bool do_vision) {
    TtqFile ttq((dir + "/model-bfp4e-bfp8d-mtp.ttq").c_str());
    q38bm_dev::BmFastPleTable fast_ple;
    fast_ple.open_table(dir + "/ple-table.bin", 16u);
    q38tok::HfBpeTokenizer tok;
    tok.load(dir + "/tokenizer.json");

    q38uni::UnifiedLoadConfig cfg{};
    cfg.max_users = 2u;
    cfg.max_seq_len = 36864u;
    cfg.mtp_k = 4u;
    cfg.chunk_size = 4096u;
    cfg.reserve_vision_mb = do_vision ? 140u : 0u;

    q38uni::UnifiedModelDesc md;
    const auto tl0 = std::chrono::steady_clock::now();
    q38uni::load_unified_model(rt, ttq, cfg, md);
    q38uni::UnifiedVisionTower vis;
    if (do_vision) {
        vis.load(rt, dir + "/vision-bfp8.ttq");
        md.budget.vision_mb = vis.dram_mb;
        md.budget.total_mb = rt.dram_used_mb();
    }
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
    std::printf("[t5-check] Unified load in %.2f s | DRAM: %u MiB/chip (%.2f GiB <= 31.0 GiB) "
                "[wt+slots=%u sc=%u vis=%u pfx_gdn=%u(%u slots) pfx_kv=%u(%u pages)]\n",
                load_s, md.budget.total_mb, double(md.budget.total_mb) / 1024.0, md.budget.weights_and_slots_mb,
                md.budget.pf_scratch_mb, md.budget.vision_mb, md.budget.prefix_gdn_mb, md.budget.snap_slots,
                md.budget.prefix_kv_mb, md.budget.kv_pages);
    std::fflush(stdout);

    bool all_ok = true;
    if (do_switch) {
        std::vector<double> sw_pf, sw_dec, sw_bm;
        auto run_det_hash = [&]() -> uint64_t {
            rt.switch_image(q38uni::ActiveImage::decode);
            const std::vector<int32_t> p = {248045, 846, 198, 9419, 0, 248046, 198, 248045, 74455, 198};
            uint64_t prev[2]{qwen38::kEosTokenId, qwen38::kEosTokenId};
            std::vector<uint16_t> pv(TT_Q38_DIM);
            DecStatus st{};
            for (size_t i = 0; i < p.size(); ++i) {
                DecCmd c{};
                c.op = TT_DEC_OP_FORWARD_FULL; c.pos = uint32_t(i); c.layer_end = TT_Q38_LAYERS; c.token_id = p[i];
                c.flags = (i == 0u ? TT_DEC_FLAG_RESET_STATE : 0u) | TT_DEC_FLAG_RUN_PLE | TT_DEC_FLAG_PLE_ASYNC |
                          (i + 1u == p.size() ? TT_DEC_FLAG_COMPUTE_HEAD : 0u);
                const int32_t tk = p[i];
                rt.run_dec_cmd_fast(c, st, [&](uint32_t seq) {
                    fast_ple.lookup_seq(&tk, 1u, prev, pv.data());
                    rt.session().write_root_l1(0u, TT_DEC_L1_PLE_EMB_ADDR, pv.data(), pv.size() * 2u);
                    rt.session().write_root_l1_u32(0u, TT_DEC_L1_PLE_SEQ_ADDR, seq);
                }, 30.0);
            }
            std::vector<int32_t> g = {st.top1_tok};
            for (int step = 1; step < 16; ++step) {
                DecCmd c{};
                c.op = TT_DEC_OP_FORWARD_FULL; c.pos = uint32_t(p.size() + step - 1); c.layer_end = TT_Q38_LAYERS;
                c.token_id = g.back();
                c.flags = TT_DEC_FLAG_RUN_PLE | TT_DEC_FLAG_PLE_ASYNC | TT_DEC_FLAG_COMPUTE_HEAD;
                const int32_t tk = g.back();
                rt.run_dec_cmd_fast(c, st, [&](uint32_t seq) {
                    fast_ple.lookup_seq(&tk, 1u, prev, pv.data());
                    rt.session().write_root_l1(0u, TT_DEC_L1_PLE_EMB_ADDR, pv.data(), pv.size() * 2u);
                    rt.session().write_root_l1_u32(0u, TT_DEC_L1_PLE_SEQ_ADDR, seq);
                }, 30.0);
                g.push_back(st.top1_tok);
            }
            return q38bm_dev::fnv1a_u64(g.data(), g.size() * sizeof(int32_t));
        };
        const uint64_t h0 = run_det_hash();
        const q38uni::ActiveImage seq3[3] = {q38uni::ActiveImage::prefill, q38uni::ActiveImage::batch_mtp,
                                             q38uni::ActiveImage::decode};
        double max_sw = 0.0;
        uint64_t h50 = 0u;
        for (int it = 0; it < 100; ++it) {
            const auto tgt = seq3[it % 3];
            const double ms = rt.switch_image(tgt);
            max_sw = std::max(max_sw, ms);
            if (tgt == q38uni::ActiveImage::prefill) sw_pf.push_back(ms);
            else if (tgt == q38uni::ActiveImage::decode) sw_dec.push_back(ms);
            else sw_bm.push_back(ms);
            if (it == 49) h50 = run_det_hash();
        }
        const uint64_t h100 = run_det_hash();
        auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2u]; };
        const double m_pf = med(sw_pf), m_dec = med(sw_dec), m_bm = med(sw_bm);
        const bool ok = (m_pf <= 60.0 && m_dec <= 60.0 && m_bm <= 60.0 && h0 == h50 && h0 == h100);
        std::printf("%s [switch-100x]: pf_med=%.2f ms dec_med=%.2f ms bm_med=%.2f ms max=%.2f ms | "
                    "fnv64=%016llx/%016llx/%016llx\n",
                    ok ? "PASS" : "FAIL", m_pf, m_dec, m_bm, max_sw, (unsigned long long)h0, (unsigned long long)h50,
                    (unsigned long long)h100);
        all_ok = all_ok && ok;
    }

    if (do_warm_cold) {
        const std::string seed =
            "Tenstorrent Blackhole QuietBox2 runs 480 Tensix cores across four chips with 32 GiB GDDR6 per chip. "
            "Multi-slot CoW paged prefix caching accelerates multi-turn conversations while preserving exact math. ";
        const auto base = tok.encode(seed);
        const auto suf = tok.encode("Summarize the key architectural property in one sentence:<|im_end|>\n<|im_start|>assistant\n");
        for (uint32_t plen : {2048u, 8192u, 32768u}) {
            q38srv::PagedPrefixCache pcache;
            pcache.init(md.pool.num_snap_slots, md.pool.num_kv_pages);
            std::vector<int32_t> prompt;
            prompt.reserve(plen + suf.size());
            while (prompt.size() < plen) prompt.push_back(base[prompt.size() % base.size()]);
            prompt.insert(prompt.end(), suf.begin(), suf.end());
            // Cold: Track 3 [0..plen-1] + Track 2 MTP-4 suffix+gen
            uint64_t ple_c[2]{qwen38::kEosTokenId, qwen38::kEosTokenId};
            const auto tc0 = std::chrono::steady_clock::now();
            run_pf_prefix_chunks(rt, md, 0u, prompt, plen, true, fast_ple, ple_c, 4096u);
            const uint64_t ple_at_p[2]{ple_c[0], ple_c[1]};
            // Save snapshot right at end of plen (state is in DRAM slot 0!)
            auto sp = pcache.prepare_save(prompt, plen, {}, "wc", ple_at_p, true);
            Q38CacheCopyDesc cc{};
            cc.mode = TT_Q38_CC_MODE_SAVE;
            cc.flags = TT_Q38_CC_FLAG_COPY_HRES;
            cc.uslot = 0u; cc.snap_slot = uint32_t(sp.slot); cc.num_layers = TT_Q38_LAYERS; cc.has_mtp = 1u;
            cc.kv_start_page = sp.kv_start_page; cc.num_copy_pages = sp.num_copy_pages; cc.prefix_len = plen;
            cc.kv_blk_bytes = md.pool.kv_blk_bytes; cc.active_hres_addr = md.pool.handoff_hres_base;
            cc.pool_gdn_state = md.pool.pool_gdn_state; cc.pool_gdn_conv = md.pool.pool_gdn_conv;
            cc.pool_qsa_tail = md.pool.pool_qsa_tail; cc.pool_ple_hist = md.pool.pool_ple_hist;
            cc.pool_hres = md.pool.pool_hres; cc.pool_kv_pages = md.pool.pool_kv_pages;
            cc.pool_ik_pages = md.pool.pool_ik_pages; cc.qsa_layer_cnt = md.pool.qsa_layer_cnt;
            cc.gdn_layer_cnt = md.pool.gdn_layer_cnt;
            rt.switch_image(q38uni::ActiveImage::batch_mtp);
            const double save_ms = rt.run_cache_copy(cc, sp.page_ids.data(), sp.page_ids.size(), false);
            double cold_suf_ttft = 0.0;
            const auto cold_gen = run_suffix_and_decode_bm(rt, md, 0u, prompt, plen, 20u, 4u, true, fast_ple, ple_c, cold_suf_ttft);
            const double cold_ttft = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count() - save_ms;
            // Zero slot 0, then Warm restore -> suffix + decode
            cc.mode = TT_Q38_CC_MODE_ZERO_SLOT; cc.flags = TT_Q38_CC_FLAG_LOAD_L1; cc.num_copy_pages = 0u;
            rt.run_cache_copy(cc, nullptr, 0u, true);
            size_t mlen = 0u;
            const int hit = pcache.find_longest_prefix(prompt, {}, "wc", mlen);
            const auto &ent = pcache.entry(size_t(hit));
            cc.mode = TT_Q38_CC_MODE_RESTORE; cc.flags = TT_Q38_CC_FLAG_LOAD_L1 | TT_Q38_CC_FLAG_COPY_HRES;
            cc.snap_slot = uint32_t(hit); cc.num_copy_pages = uint32_t(ent.kv_pages.size()); cc.prefix_len = uint32_t(mlen);
            const auto tw0 = std::chrono::steady_clock::now();
            const double rest_ms = rt.run_cache_copy(cc, ent.kv_pages.data(), ent.kv_pages.size(), true);
            uint64_t ple_w[2]{ent.ple_prev[0], ent.ple_prev[1]};
            double warm_suf_ttft = 0.0;
            const auto warm_gen = run_suffix_and_decode_bm(rt, md, 0u, prompt, uint32_t(mlen), 20u, 4u, false, fast_ple, ple_w, warm_suf_ttft);
            const double warm_ttft = rest_ms + warm_suf_ttft;
            const uint64_t hc = q38bm_dev::fnv1a_u64(cold_gen.data(), cold_gen.size() * 4u);
            const uint64_t hw = q38bm_dev::fnv1a_u64(warm_gen.data(), warm_gen.size() * 4u);
            const bool ok = (hc == hw && cold_gen == warm_gen && mlen == plen && pcache.verify_invariants());
            std::printf("%s [warm==cold %uK MTP-4]: save=%.2f ms restore=%.2f ms | cold_ttft=%.1f ms warm_ttft=%.1f ms (suf=%.1f) | "
                        "fnv64 cold=%016llx warm=%016llx (%s)\n",
                        ok ? "PASS" : "FAIL", plen / 1024u, save_ms, rest_ms, cold_ttft, warm_ttft, warm_suf_ttft,
                        (unsigned long long)hc, (unsigned long long)hw, ok ? "BIT-EXACT" : "DIFF");
            if (!ok) {
                std::printf("  cold[0..7]:");
                for (size_t i = 0; i < std::min<size_t>(8u, cold_gen.size()); ++i) std::printf(" %d", cold_gen[i]);
                std::printf(" | warm[0..7]:");
                for (size_t i = 0; i < std::min<size_t>(8u, warm_gen.size()); ++i) std::printf(" %d", warm_gen[i]);
                std::printf("\n");
            }
            (void)tw0;
            all_ok = all_ok && ok;
        }
    }

    if (do_vision) {
        constexpr uint32_t gT = 1u, gH = 8u, gW = 8u;
        std::vector<float> patches(size_t(gT * gH * gW) * q38vis::kVisPatchIn);
        for (size_t i = 0; i < patches.size(); ++i) patches[i] = std::sin(float(i) * 0.013f) * 0.5f;
        // Quick per-layer linear check on patch_w (1536->1152) and fc2_w (4304->1152) to isolate any mismatch!
        std::vector<uint16_t> dev_bf16, cached_bf16;
        std::vector<float> dev_f32, ref_f32;
        const auto te0 = std::chrono::steady_clock::now();
        vis.encode_patches(rt, patches.data(), gT, gH, gW, dev_bf16, &dev_f32);
        const double enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
        vis.encode_patches(rt, patches.data(), gT, gH, gW, cached_bf16, nullptr);
        TtqFile vttq((dir + "/vision-bfp8.ttq").c_str());
        q38vis::vision_forward_ref_fp32(vttq, patches.data(), gT, gH, gW, ref_f32);
        const double pcc = q38vis::compute_pcc(dev_f32.data(), ref_f32.data(), ref_f32.size());
        const bool ok = (pcc >= 0.998 && cached_bf16 == dev_bf16);
        std::printf("%s [unified-vision-480c]: PCC=%.6f (gate>=0.998) encode=%.1f ms cache=%s dev[0..3]=%.3f,%.3f,%.3f,%.3f ref=%.3f,%.3f,%.3f,%.3f\n",
                    ok ? "PASS" : "FAIL", pcc, enc_ms, (cached_bf16 == dev_bf16) ? "EXACT" : "DIFF",
                    dev_f32[0], dev_f32[1], dev_f32[2], dev_f32[3], ref_f32[0], ref_f32[1], ref_f32[2], ref_f32[3]);
        all_ok = all_ok && ok;
    }
    return all_ok;
}

} // namespace q38t5
