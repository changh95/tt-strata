// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Step 2 PLE & MTP+LM-Head Verification Gates (`pf-ple`, `pf-mtp`):
// - `pf-ple`: verifies sequence-sharded PLE key/val + 9-tok cross-chip halo + dilation-3 conv1d + H_res + conv_hist!
// - `pf-mtp`: verifies 4-stream MTP input fusion (global 10240 norm) AND Term GR + 120-core BFP8 LM Head argmax!
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "qwen38_math.h"
#include "qwen38_pf_rt.h"
#include "qwen38_ref.h"
#include "requant.h"

namespace q38pf_chk {

template <typename Rng, typename PackA, typename PackW>
bool check_ple_gate(q38pf_rt::Qwen38PfRuntime &rt, PackA pack_a, PackW pack_w) {
    const bool sil = rt.is_silicon();
    const size_t nc = rt.num_chips();
    const uint32_t T = sil ? 2048u : uint32_t(nc) * 64u;
    const uint32_t valid_len = T - 3u; // Test non-9-multiple end_pos conv_hist ring!
    const uint32_t t_loc = T / uint32_t(nc), sm = t_loc >> 6, ch_slots = (sm + 7u) >> 3;
    (void)t_loc;

    std::vector<PfLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(PfLayerDesc));
    PfGlobalDesc gd{};
    PfPleDesc ple{};
    PfScratchDesc sc{};
    sc.ple_emb_addr = rt.alloc_dram_all_ch(ch_slots * 40u * 8192u);
    sc.hres_addr = rt.alloc_dram_all_ch(ch_slots * 160u * 8192u);
    sc.gr_up_addr = rt.alloc_dram_all_ch(ch_slots * 160u * 8192u);
    sc.x_act_addr = rt.alloc_dram_all_ch(ch_slots * 40u * 8192u);
    sc.aux_work_addr = rt.alloc_dram_all_ch(8u * 1024u * 1024u);
    sc.aux_work_bytes = 8u * 1024u * 1024u;

    ple.enabled = 1u;
    ple.norm_key_addr = rt.alloc_dram_all_ch(5120u);
    ple.norm_query_addr = rt.alloc_dram_all_ch(5120u);
    ple.norm_conv_addr = rt.alloc_dram_all_ch(5120u);
    ple.conv_w_addr = rt.alloc_dram_all_ch(20480u);
    ple.conv_hist_addr = rt.alloc_dram_all_ch(46080u);
    ple.key_mm_addr = rt.alloc_dram_all_ch(160u * 160u * 1088u);
    ple.val_mm_addr = rt.alloc_dram_all_ch(40u * 160u * 1088u);

    Rng rng;
    std::vector<float> emb_f(size_t(T) * TT_Q38_DIM), kw_f(10240u * TT_Q38_DIM), vw_f(TT_Q38_DIM * TT_Q38_DIM), kq, vq;
    for (float &v : emb_f)
        v = rng.next_f32() * 0.4f;
    for (float &v : kw_f)
        v = rng.next_f32() * 0.08f;
    for (float &v : vw_f)
        v = rng.next_f32() * 0.08f;
    pack_w(rt, ple.key_mm_addr, kw_f, 10240u, TT_Q38_DIM, 16u, TT_MM_FMT_BFP8, kq);
    pack_w(rt, ple.val_mm_addr, vw_f, TT_Q38_DIM, TT_Q38_DIM, 16u, TT_MM_FMT_BFP8, vq);

    // Upload seq-sharded `ple_emb_addr` per chip + `H_res` + PLE norm/conv weights!
    std::vector<float> hres(4u * size_t(T) * TT_Q38_DIM);
    for (float &v : hres)
        v = rng.next_f32() * 0.5f;
    std::vector<uint16_t> nk_w(4u * TT_Q38_DIM), nq_w(4u * TT_Q38_DIM), nc_w(4u * TT_Q38_DIM), cw(4u * TT_Q38_DIM * 4u);
    for (auto &v : nk_w) v = q38_f32_to_bf16(rng.next_f32() * 0.2f);
    for (auto &v : nq_w) v = q38_f32_to_bf16(rng.next_f32() * 0.2f);
    for (auto &v : nc_w) v = q38_f32_to_bf16(rng.next_f32() * 0.2f);
    for (auto &v : cw) v = q38_f32_to_bf16(rng.next_f32() * 0.3f);

    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple, sc);
        // Pack chip `c`'s `[t_loc, 2560]` embeddings directly into `sc.ple_emb_addr`!
        std::array<std::vector<uint8_t>, 8> eb;
        for (uint32_t mb = 0u; mb < sm; ++mb) {
            const uint32_t ch = mb & 7u, cb = mb >> 3;
            const size_t need = size_t(cb + 1u) * 40u * 8192u;
            if (eb[ch].size() < need) eb[ch].resize(need, 0u);
            for (uint32_t gn = 0u; gn < 40u; ++gn) {
                auto *dst = (uint16_t *)(eb[ch].data() + (size_t(cb) * 40u + gn) * 8192u);
                for (uint32_t fc = 0u; fc < 4u; ++fc)
                    for (uint32_t r = 0u; r < 64u; ++r)
                        for (uint32_t l = 0u; l < 16u; ++l)
                            dst[(fc * 64u + r) * 16u + l] = q38_f32_to_bf16(
                                emb_f[size_t(uint32_t(c) * t_loc + mb * 64u + r) * TT_Q38_DIM + gn * 64u + fc * 16u + l]);
            }
        }
        for (uint32_t ch = 0u; ch < 8u; ++ch)
            if (!eb[ch].empty())
                rt.session().write_dram(c, ch, sc.ple_emb_addr, eb[ch].data(), eb[ch].size());
        for (uint32_t s = 0u; s < 4u; ++s) {
            std::vector<uint16_t> cw_t(4u * TT_Q38_DIM);
            const uint16_t *cs = cw.data() + s * TT_Q38_DIM * 4u;
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i)
                for (uint32_t tp = 0u; tp < 4u; ++tp)
                    cw_t[tp * TT_Q38_DIM + i] = cs[i * 4u + tp];
            rt.session().write_dram(c, s, ple.norm_key_addr, nk_w.data() + s * TT_Q38_DIM, 5120u);
            rt.session().write_dram(c, s, ple.norm_query_addr, nq_w.data() + s * TT_Q38_DIM, 5120u);
            rt.session().write_dram(c, s, ple.norm_conv_addr, nc_w.data() + s * TT_Q38_DIM, 5120u);
            rt.session().write_dram(c, s, ple.conv_w_addr, cw_t.data(), 20480u);
            std::vector<uint16_t> hb(4096u);
            for (uint32_t lgm = 0u; lgm < sm; ++lgm) {
                for (uint32_t gn = 0u; gn < 40u; ++gn) {
                    for (uint32_t fc = 0u; fc < 4u; ++fc)
                        for (uint32_t r = 0u; r < 64u; ++r) {
                            const uint32_t tg = uint32_t(c) * t_loc + (lgm << 6) + r;
                            const float *sp = hres.data() + (size_t(s) * T + tg) * TT_Q38_DIM + (gn * 4u + fc) * 16u;
                            uint16_t *dp = hb.data() + (fc * 64u + r) * 16u;
                            for (uint32_t l = 0u; l < 16u; ++l) dp[l] = q38_f32_to_bf16(sp[l]);
                        }
                    rt.session().write_dram(c, lgm & 7u,
                                            sc.hres_addr + (((lgm >> 3) * 160u) + s * 40u + gn) * 8192u, hb.data(),
                                            8192u);
                }
            }
        }
    }

    PfCmd cmd{};
    cmd.op = TT_PF_OP_PLE_TEST;
    cmd.pos0 = 0u;
    cmd.seq_len = T;
    cmd.valid_len = valid_len;
    cmd.flags = TT_PF_FLAG_RELOAD_DESC | TT_PF_FLAG_RESET_STATE;
    std::vector<PfStatus> sts;
    rt.run_cmd(cmd, sts, 120.0);
    uint32_t mc = 0u;
    for (const auto &s : sts)
        mc = std::max(mc, s.total_cycles);
    const double ms = double(mc) / 1350000.0;

    // Exact sequential `qwen38::ple_stream_step` host reference reading actual `gr_up` (keys) and `x_act` (values)!
    std::vector<uint16_t> hist_ref(4u * 9u * TT_Q38_DIM, 0u);
    std::vector<uint16_t> hres_ref(4u * size_t(valid_len) * TT_Q38_DIM);
    for (uint32_t s = 0u; s < 4u; ++s)
        for (uint32_t t = 0u; t < valid_len; ++t)
            for (uint32_t d = 0u; d < TT_Q38_DIM; ++d)
                hres_ref[(size_t(s) * valid_len + t) * TT_Q38_DIM + d] =
                    q38_f32_to_bf16(hres[(size_t(s) * T + t) * TT_Q38_DIM + d]);

    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t lgm = 0u; lgm < sm; ++lgm) {
            const uint32_t t0 = uint32_t(c) * t_loc + lgm * 64u;
            if (t0 >= valid_len)
                break;
            std::vector<uint16_t> kb(160u * 4096u), vb(40u * 4096u);
            rt.session().read_dram(c, lgm & 7u, sc.gr_up_addr + (lgm >> 3) * 160u * 8192u, kb.data(), kb.size() * 2u);
            rt.session().read_dram(c, lgm & 7u, sc.x_act_addr + (lgm >> 3) * 40u * 8192u, vb.data(), vb.size() * 2u);
            const uint32_t nr = std::min(64u, valid_len - t0);
            for (uint32_t r = 0u; r < nr; ++r) {
                const uint32_t t = t0 + r;
                uint16_t val_t[TT_Q38_DIM];
                for (uint32_t f = 0u; f < 160u; ++f)
                    std::memcpy(val_t + f * 16u, vb.data() + (f >> 2) * 4096u + ((f & 3u) * 64u + r) * 16u, 32u);
                for (uint32_t s = 0u; s < 4u; ++s) {
                    uint16_t key_t[TT_Q38_DIM];
                    for (uint32_t f = 0u; f < 160u; ++f)
                        std::memcpy(key_t + f * 16u, kb.data() + (s * 40u + (f >> 2)) * 4096u + ((f & 3u) * 64u + r) * 16u,
                                    32u);
                    qwen38::ple_stream_step(key_t, val_t, nk_w.data() + s * TT_Q38_DIM, nq_w.data() + s * TT_Q38_DIM,
                                            nc_w.data() + s * TT_Q38_DIM, cw.data() + s * TT_Q38_DIM * 4u,
                                            hist_ref.data() + s * 9u * TT_Q38_DIM, t,
                                            hres_ref.data() + (size_t(s) * valid_len + t) * TT_Q38_DIM);
                }
            }
        }
    }
    // Check final valid token's `H_res` AND all 9 slots of `ple.conv_hist_addr` on chip 0 (verifies cross-chip replication!)
    const uint32_t lt = valid_len - 1u, lc = lt / t_loc, ltl = lt - lc * t_loc;
    const uint32_t l_lgm = ltl >> 6, l_lr = ltl & 63u;
    double hr_err = 0.0, hr_sq = 0.0, ch_err = 0.0, ch_sq = 0.0;
    for (uint32_t s = 0u; s < 4u; ++s) {
        std::vector<uint16_t> hg(TT_Q38_DIM);
        for (uint32_t f = 0u; f < 160u; ++f) {
            const uint32_t gn = f >> 2, fc = f & 3u;
            rt.session().read_dram(lc, l_lgm & 7u,
                                   sc.hres_addr + (((l_lgm >> 3) * 160u) + s * 40u + gn) * 8192u + fc * 2048u +
                                       l_lr * 32u,
                                   hg.data() + f * 16u, 32u);
        }
        for (uint32_t d = 0u; d < TT_Q38_DIM; ++d) {
            const double got_v = double(q38_bf16_to_f32(hg[d]));
            const double ref = double(q38_bf16_to_f32(hres_ref[(size_t(s) * valid_len + lt) * TT_Q38_DIM + d]));
            hr_err += (got_v - ref) * (got_v - ref);
            hr_sq += ref * ref;
        }
        std::vector<uint16_t> cg(9u * TT_Q38_DIM);
        rt.session().read_dram(0u, s, ple.conv_hist_addr, cg.data(), 46080u);
        for (uint32_t i = 0u; i < 9u * TT_Q38_DIM; ++i) {
            const double got = double(q38_bf16_to_f32(cg[i]));
            const double ref = double(q38_bf16_to_f32(hist_ref[s * 9u * TT_Q38_DIM + i]));
            ch_err += (got - ref) * (got - ref);
            ch_sq += ref * ref;
        }
    }
    const double hr_rel = std::sqrt(hr_err / std::max(hr_sq, 1e-12));
    const double ch_rel = std::sqrt(ch_err / std::max(ch_sq, 1e-12));
    const bool pass = (hr_rel < 0.015) && (ch_rel < 0.015);
    std::printf("  [%s] pf-ple T=%u valid=%u hres_rel=%.3e conv_hist_rel=%.3e | %.3f ms\n", pass ? "PASS" : "FAIL", T,
                valid_len, hr_rel, ch_rel, ms);
    std::fflush(stdout);
    (void)pack_a;
    return pass;
}

template <typename Rng, typename PackA, typename PackW>
bool check_mtp_gate(q38pf_rt::Qwen38PfRuntime &rt, PackA pack_a, PackW pack_w) {
    const bool sil = rt.is_silicon();
    const size_t nc = rt.num_chips();
    const uint32_t T = sil ? 2048u : uint32_t(nc) * 64u;
    const uint32_t valid_len = T - 3u;
    const uint32_t t_loc = T / uint32_t(nc), sm = t_loc >> 6, ch_slots = (sm + 7u) >> 3;
    (void)t_loc;
    const uint32_t lm_strips = sil ? 3880u : 16u; // Real 248K vocab on silicon, 256/1024 vocab on sim!

    std::vector<PfLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(PfLayerDesc));
    PfGlobalDesc gd{};
    PfPleDesc ple{};
    PfScratchDesc sc{};
    sc.tokens_dram_addr = rt.alloc_dram_ch0((T + 16u) * 4u);
    sc.hres_addr = rt.alloc_dram_all_ch(ch_slots * 160u * 8192u);
    sc.norm_res_addr = rt.alloc_dram_all_ch(4u * ch_slots * 40u * 8192u);
    sc.gr_ctrl_addr = rt.alloc_dram_all_ch(0x180000u);
    sc.gr_up_addr = rt.alloc_dram_all_ch(4u * ch_slots * 40u * 8192u);
    sc.x_act_addr = rt.alloc_dram_all_ch(uint32_t(nc) * ch_slots * 40u * 8192u);
    sc.aux_work_addr = rt.alloc_dram_all_ch(1024u * 1024u);

    gd.term_gr.hc_norm_addr = rt.alloc_dram_all_ch(5120u);
    gd.term_gr.down_n_blocks = 5u;
    gd.term_gr.down_mm_addr = rt.alloc_dram_all_ch(5u * 640u * 1088u);
    gd.term_gr.up_mm_addr = rt.alloc_dram_all_ch(160u * 20u * 1088u);
    gd.mtp_pre_norm_emb = rt.alloc_dram_ch0(5120u);
    gd.mtp_pre_norm_hid = rt.alloc_dram_all_ch(5120u);
    gd.mtp_fc_emb_mm = rt.alloc_dram_all_ch(40u * 160u * 1088u);
    gd.mtp_fc_hid_mm = rt.alloc_dram_all_ch(40u * 160u * 1088u);
    gd.embed_dram_addr = rt.alloc_dram_all_ch(8u * 5120u); // 64 tiny vocab embeds (tok_id in 0..63)
    gd.lm_head_strips = lm_strips;
    gd.lm_head_addr = rt.alloc_dram_all_ch(((lm_strips + 7u) >> 3) * TT_Q38_DIM * 17u);
    gd.logits_dram_addr = rt.alloc_dram_all_ch(((lm_strips + 7u) >> 3) * 64u);

    Rng rng;
    std::vector<uint32_t> toks(T);
    for (uint32_t t = 0u; t < T; ++t)
        toks[t] = (t * 13u + 7u) & 63u;
    std::vector<uint16_t> emb_tbl(64u * TT_Q38_DIM), ne_w(TT_Q38_DIM), nh_w(4u * TT_Q38_DIM), hc_w(4u * TT_Q38_DIM);
    for (auto &v : emb_tbl) v = q38_f32_to_bf16(rng.next_f32() * 0.4f);
    for (auto &v : ne_w) v = q38_f32_to_bf16(rng.next_f32() * 0.2f);
    for (auto &v : nh_w) v = q38_f32_to_bf16(rng.next_f32() * 0.2f);
    for (auto &v : hc_w) v = q38_f32_to_bf16(rng.next_f32() * 0.2f);

    std::vector<float> fe(2560u * 2560u), fh(2560u * 2560u), td(320u * 10240u), tu(10240u * 320u), feq, fhq, tdq, tuq;
    for (float &v : fe) v = rng.next_f32() * 0.08f;
    for (float &v : fh) v = rng.next_f32() * 0.08f;
    for (float &v : td) v = rng.next_f32() * 0.04f;
    for (float &v : tu) v = rng.next_f32() * 0.12f;
    pack_w(rt, gd.mtp_fc_emb_mm, fe, 2560u, 2560u, 16u, TT_MM_FMT_BFP8, feq);
    pack_w(rt, gd.mtp_fc_hid_mm, fh, 2560u, 2560u, 16u, TT_MM_FMT_BFP8, fhq);
    pack_w(rt, gd.term_gr.down_mm_addr, td, 320u, 10240u, 40u, TT_MM_FMT_BFP8, tdq);
    pack_w(rt, gd.term_gr.up_mm_addr, tu, 10240u, 320u, 20u, TT_MM_FMT_BFP8, tuq);

    // Upload H_res[4][T][2560] + embeds + lm_head (with one huge spiked winner row so argmax is unambiguous!)
    std::vector<float> hres(4u * size_t(T) * TT_Q38_DIM);
    for (float &v : hres)
        v = rng.next_f32() * 0.5f;
    const uint32_t win_chip = uint32_t(nc - 1u), win_s = lm_strips - 1u, win_l = 5u;
    const uint32_t win_vid = win_chip * lm_strips * 16u + win_s * 16u + win_l;
    std::vector<uint8_t> lm_zero(((lm_strips + 7u) >> 3) * TT_Q38_DIM * 17u, 0u);
    std::vector<float> win_strip_f(16u * TT_Q38_DIM, 0.0f);
    for (uint32_t k = 0u; k < TT_Q38_DIM; ++k)
        win_strip_f[win_l * TT_Q38_DIM + k] = (k & 1u) ? 0.5f : 0.5f;
    std::vector<uint8_t> win_strip_pk(TT_Q38_DIM * 17u);
    pack_bfp8_qstrip(win_strip_f.data(), TT_Q38_DIM, win_strip_pk.data());

    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple, sc);
        rt.session().write_dram(c, 0u, sc.tokens_dram_addr, toks.data(), T * 4u);
        rt.session().write_dram(c, 0u, gd.mtp_pre_norm_emb, ne_w.data(), 5120u);
        for (uint32_t tid = 0u; tid < 64u; ++tid)
            rt.session().write_dram(c, tid & 7u, gd.embed_dram_addr + (tid >> 3) * 5120u,
                                    emb_tbl.data() + tid * TT_Q38_DIM, 5120u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            rt.session().write_dram(c, s, gd.mtp_pre_norm_hid, nh_w.data() + s * TT_Q38_DIM, 5120u);
            rt.session().write_dram(c, s, gd.term_gr.hc_norm_addr, hc_w.data() + s * TT_Q38_DIM, 5120u);
            std::vector<uint16_t> hb(4096u);
            for (uint32_t lgm = 0u; lgm < sm; ++lgm) {
                for (uint32_t gn = 0u; gn < 40u; ++gn) {
                    for (uint32_t fc = 0u; fc < 4u; ++fc)
                        for (uint32_t r = 0u; r < 64u; ++r) {
                            const uint32_t tg = uint32_t(c) * t_loc + (lgm << 6) + r;
                            const float *sp = hres.data() + (size_t(s) * T + tg) * TT_Q38_DIM + (gn * 4u + fc) * 16u;
                            uint16_t *dp = hb.data() + (fc * 64u + r) * 16u;
                            for (uint32_t l = 0u; l < 16u; ++l) dp[l] = q38_f32_to_bf16(sp[l]);
                        }
                    rt.session().write_dram(c, lgm & 7u,
                                            sc.hres_addr + (((lgm >> 3) * 160u) + s * 40u + gn) * 8192u, hb.data(),
                                            8192u);
                }
            }
        }
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            rt.session().write_dram(c, ch, gd.lm_head_addr, lm_zero.data(), lm_zero.size());
        }
    }
    // Make final token `H_res` positive so dot with `+0.5` winner strip is strictly positive!
    std::vector<uint16_t> pos_h(16u, q38_f32_to_bf16(1.0f));
    const uint32_t lt = valid_len - 1u, lc = lt / t_loc, ltl = lt - lc * t_loc;
    const uint32_t l_lgm = ltl >> 6, l_lr = ltl & 63u;
    for (uint32_t s = 0u; s < 4u; ++s)
        for (uint32_t f = 0u; f < 160u; ++f) {
            const uint32_t gn = f >> 2, fc = f & 3u;
            rt.session().write_dram(lc, l_lgm & 7u,
                                    sc.hres_addr + (((l_lgm >> 3) * 160u) + s * 40u + gn) * 8192u + fc * 2048u +
                                        l_lr * 32u,
                                    pos_h.data(), 32u);
        }
    rt.session().write_dram(win_chip, win_s & 7u, gd.lm_head_addr + (win_s >> 3) * TT_Q38_DIM * 17u,
                            win_strip_pk.data(), win_strip_pk.size());

    // 1. Test Term GR + 120-core BFP8 LM Head argmax (`arg0 = 1`)!
    PfCmd cmd{};
    cmd.op = TT_PF_OP_MTP_TEST;
    cmd.seq_len = T;
    cmd.valid_len = valid_len;
    cmd.arg0 = 1u;
    cmd.flags = TT_PF_FLAG_RELOAD_DESC | TT_PF_FLAG_DUMP_LOGITS;
    std::vector<PfStatus> sts;
    rt.run_cmd(cmd, sts, 60.0);
    const double head_ms = double(sts[0].total_cycles) / 1350000.0;
    const bool head_ok = (uint32_t(sts[0].top1_tok) == win_vid);

    // 2. Test 4-stream MTP input fusion (`arg0 = 0`) vs exact CPU reference on token `t = 0`!
    cmd.arg0 = 0u;
    cmd.flags = 0u;
    rt.run_cmd(cmd, sts, 60.0);
    const double mtp_ms = double(sts[0].total_cycles) / 1350000.0;
    uint16_t emb1[TT_Q38_DIM], emb_n[TT_Q38_DIM], h0_bf[10240], h0_n[10240];
    std::memcpy(emb1, emb_tbl.data() + toks[1] * TT_Q38_DIM, 5120u);
    qwen38::zero_centered_rms_norm(emb1, ne_w.data(), emb_n, TT_Q38_DIM, TT_Q38_DIM);
    for (uint32_t s = 0u; s < 4u; ++s)
        for (uint32_t d = 0u; d < TT_Q38_DIM; ++d)
            h0_bf[s * TT_Q38_DIM + d] = q38_f32_to_bf16(hres[(size_t(s) * T + 0u) * TT_Q38_DIM + d]);
    qwen38::zero_centered_rms_norm(h0_bf, nh_w.data(), h0_n, 10240u, 10240u);
    std::vector<float> ep(TT_Q38_DIM, 0.0f);
    for (uint32_t r = 0u; r < TT_Q38_DIM; ++r) {
        double a = 0.0;
        for (uint32_t k = 0u; k < TT_Q38_DIM; ++k)
            a += double(q38_bf16_to_f32(emb_n[k])) * double(feq[size_t(r) * TT_Q38_DIM + k]);
        ep[r] = float(a);
    }
    double sq_err = 0.0, sq_ref = 0.0;
    for (uint32_t s = 0u; s < 4u; ++s) {
        std::vector<uint16_t> got(TT_Q38_DIM);
        for (uint32_t f = 0u; f < 160u; ++f) {
            const uint32_t gn = f >> 2, fc = f & 3u;
            rt.session().read_dram(0u, 0u, sc.hres_addr + (s * 40u + gn) * 8192u + fc * 2048u, got.data() + f * 16u,
                                   32u);
        }
        for (uint32_t r = 0u; r < TT_Q38_DIM; ++r) {
            double a = 0.0;
            for (uint32_t k = 0u; k < TT_Q38_DIM; ++k)
                a += double(q38_bf16_to_f32(h0_n[s * TT_Q38_DIM + k])) * double(fhq[size_t(r) * TT_Q38_DIM + k]);
            const double ref = a + double(ep[r]);
            const double gv = double(q38_bf16_to_f32(got[r]));
            sq_err += (gv - ref) * (gv - ref);
            sq_ref += ref * ref;
        }
    }
    const double rel = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
    const bool pass = head_ok && (rel < 0.03);
    std::printf("  [%s] pf-mtp T=%u valid=%u lm_top1=%d (want %u) mtp_rel=%.3e | head=%.3f ms mtp_fuse=%.3f ms\n",
                pass ? "PASS" : "FAIL", T, valid_len, sts[0].top1_tok, win_vid, rel, head_ms, mtp_ms);
    std::fflush(stdout);
    (void)pack_a;
    return pass;
}

} // namespace q38pf_chk
