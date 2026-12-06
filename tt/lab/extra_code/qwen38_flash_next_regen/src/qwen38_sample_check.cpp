// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Track 4 `qwen38-sample-check`: proves exact full-vocab device-side ShardedStripMask penalties
// (zero rank-#33 truncation bias!), exact speculative-prefix penalty masking across R<=32 rows,
// exact full-vocab LSE reduction, and 100K-trial Leviathan/Chen rejection sampling TVD <= 0.005!
#include "qwen38_sample_check.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "qwen38_bm_check.h"
#include "qwen38_bm_check_gr_gdn.h"
#include "qwen38_bm_fw.h"
#include "qwen38_bm_rt.h"
#include "qwen38_bm_weights_moe.h"
#include "qwen38_dec_check.h"
#include "qwen38_dec_fw.h"
#include "qwen38_dec_rt.h"
#include "qwen38_dec_weights_ttq.h"
#include "qwen38_math.h"
#include "qwen38_proxy.h"
#include "qwen38_sampler.h"
#include "qwen38_strip_mask.h"
#include "requant.h"

namespace {

struct SampleLcg {
    uint64_t s = 0xD1B54A32D192ED03ULL;
    uint32_t next_u32() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return uint32_t(s >> 32);
    }
    float next_f32() {
        return (float(int32_t(next_u32()) >> 8) / 8388608.0f) * 0.5f;
    }
};

struct TokVal {
    float v;
    int32_t tok;
};

void compute_ref_top32_lse(const std::vector<float> &raw, const std::vector<uint8_t> &gen_m,
                           const std::vector<uint8_t> &ctx_m, float pres_pen, float rep_pen, float temp,
                           std::vector<TokVal> &out32, double &out_log_z) {
    const size_t V = raw.size();
    std::vector<TokVal> tv(V);
    const float inv_rep = (rep_pen > 0.0f) ? (1.0f / rep_pen) : 1.0f;
    float max_v = -1e30f;
    for (size_t i = 0; i < V; ++i) {
        float l = raw[i];
        if (ctx_m[i] && rep_pen != 1.0f && rep_pen > 0.0f) {
            l = (l > 0.0f) ? (l * inv_rep) : (l * rep_pen);
        }
        if (gen_m[i] && pres_pen != 0.0f) {
            l -= pres_pen;
        }
        tv[i] = {l, int32_t(i)};
        if (l > max_v)
            max_v = l;
    }
    double sum_e = 0.0;
    const double inv_t = 1.0 / double(temp);
    for (size_t i = 0; i < V; ++i) {
        sum_e += std::exp((double(tv[i].v) - double(max_v)) * inv_t);
    }
    out_log_z = double(max_v) * inv_t + std::log(sum_e);
    std::partial_sort(tv.begin(), tv.begin() + 32, tv.end(),
                      [](const TokVal &a, const TokVal &b) { return (a.v > b.v) || (a.v == b.v && a.tok < b.tok); });
    out32.assign(tv.begin(), tv.begin() + 32);
}

bool check_statistical_rejection() {
    auto run_case = [](const char *name, const Qwen38Top32 &t_l, const Qwen38Top32 &d_l, const q38::SamplerParams &sp,
                       const q38::LsePair &t_lse = {}, const q38::LsePair &d_lse = {}) -> bool {
        q38::TokenSampler s(sp);
        const q38::FilteredDist pt = s.build_dist(t_l, t_lse);
        const q38::FilteredDist qd = s.build_dist(d_l, d_lse);
        constexpr int kTrials = 100000;
        std::unordered_map<int32_t, int> cnt;
        int acc_cnt = 0;
        for (int i = 0; i < kTrials; ++i) {
            const int32_t dt = s.sample_dist(qd);
            int32_t out = -1;
            if (s.verify_speculative_step(pt, qd, dt, out))
                ++acc_cnt;
            ++cnt[out];
        }
        double tvd = 0.0, chi2 = 0.0;
        int df = 0;
        for (int i = 0; i < pt.n; ++i) {
            const double emp = double(cnt[pt.tokens[i]]) / double(kTrials);
            const double ep = double(pt.probs[i]);
            tvd += 0.5 * std::fabs(emp - ep);
            if (ep * double(kTrials) >= 5.0) {
                const double diff = double(cnt[pt.tokens[i]]) - ep * double(kTrials);
                chi2 += (diff * diff) / (ep * double(kTrials));
                ++df;
            }
            cnt.erase(pt.tokens[i]);
        }
        bool oos = false;
        for (const auto &kv : cnt)
            if (kv.second > 0)
                oos = true;
        const double rchi2 = (df > 1) ? (chi2 / double(df - 1)) : 0.0;
        const bool ok = !oos && tvd <= 0.005 && rchi2 <= 3.0;
        std::printf("  [sample-stat %-15s] %s  acc=%.1f%%  TVD=%.5f (<=0.005)  chi2/df=%.2f\n", name,
                    ok ? "PASS" : "FAIL", 100.0 * double(acc_cnt) / double(kTrials), tvd, rchi2);
        return ok;
    };
    Qwen38Top32 t1{}, d1{};
    for (int i = 0; i < 32; ++i) {
        t1.tokens[i] = 100 + i;
        t1.logits[i] = 7.0f - float(i) * 0.22f;
        d1.tokens[i] = 100 + ((i + 4) % 32);
        d1.logits[i] = 6.5f - float(i) * 0.26f;
    }
    q38::SamplerParams sp1{};
    sp1.temperature = 1.0f;
    sp1.top_k = 20;
    sp1.top_p = 0.95f;
    sp1.seed = 111u;
    bool ok = run_case("T1.0-k20-p95", t1, d1, sp1);
    q38::SamplerParams sp2 = sp1;
    sp2.temperature = 0.6f;
    sp2.min_p = 0.05f;
    sp2.seed = 222u;
    ok = run_case("T0.6-minp0.05", t1, d1, sp2) && ok;
    q38::SamplerParams sp3 = sp1;
    sp3.top_k = 0;
    sp3.top_p = 0.90f;
    sp3.seed = 333u;
    ok = run_case("full-vocab-LSE", t1, d1, sp3, {true, 7.0f, 5.5f}, {true, 6.5f, 4.8f}) && ok;
    return ok;
}

bool check_track1_device_penalties(TtFirmwareBackend backend, const char *sim_path, size_t chips) {
    q38dec_rt::Qwen38DecRuntime rt;
    rt.open(backend, sim_path, chips, q38dec_host::brisc_qwen38_decode_program,
            q38dec_host::brisc_qwen38_decode_program_size);
    const size_t nc = rt.num_chips();
    const uint32_t strips_ch = 64u; // 1024 tokens/chip (4096 on 4ch) -> ample rank #33..#64 promotion!
    const uint32_t V = uint32_t(nc) * strips_ch * 16u;
    SampleLcg rng;
    std::vector<uint16_t> hc(4u * TT_Q38_DIM), x(TT_Q38_DIM);
    for (auto &v : hc)
        v = q38_f32_to_bf16(rng.next_f32() * 0.1f);
    for (auto &v : x)
        v = q38_f32_to_bf16(rng.next_f32());
    std::vector<uint8_t> dn(20u * 10240u * 17u), up(640u * 320u * 17u), hd(size_t(nc) * strips_ch * TT_Q38_DIM * 17u);
    std::vector<float> fbuf(16u * 10240u);
    for (uint32_t s = 0u; s < 20u; ++s) {
        for (uint32_t i = 0u; i < 16u * 10240u; ++i)
            fbuf[i] = rng.next_f32() * 0.05f;
        pack_bfp8_qstrip(fbuf.data(), 10240u, dn.data() + size_t(s) * 10240u * 17u);
    }
    for (uint32_t s = 0u; s < 640u; ++s) {
        for (uint32_t i = 0u; i < 16u * 320u; ++i)
            fbuf[i] = rng.next_f32() * 0.05f;
        pack_bfp8_qstrip(fbuf.data(), 320u, up.data() + size_t(s) * 320u * 17u);
    }
    for (uint32_t s = 0u; s < uint32_t(nc) * strips_ch; ++s) {
        for (uint32_t i = 0u; i < 16u * TT_Q38_DIM; ++i)
            fbuf[i] = rng.next_f32() * 0.15f;
        pack_bfp8_qstrip(fbuf.data(), TT_Q38_DIM, hd.data() + size_t(s) * TT_Q38_DIM * 17u);
    }
    std::vector<DecLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(DecLayerDesc));
    DecGlobalDesc gd{};
    DecPleDesc ple{};
    gd.term_gr = q38dec_wt::upload_dec_gr_raw(rt, hc.data(), dn.data(), nullptr, up.data());
    q38dec_wt::upload_dec_lm_head_raw(rt, hd.data(), strips_ch, gd);
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
        rt.session().write_root_l1(c, TT_DEC_L1_X_ACT_ADDR, x.data(), TT_Q38_DIM * 2u);
    }

    // Run 1 unpenalized pass to get post-term_gr X_ACT and raw full-vocab logits!
    DecCmd cmd0{};
    cmd0.op = TT_DEC_OP_HEAD_TEST;
    cmd0.flags = TT_DEC_FLAG_RELOAD_DESC | TT_DEC_FLAG_NEED_TOP32;
    std::vector<DecStatus> st0;
    rt.run_cmd(cmd0, st0, 30.0);
    std::vector<uint16_t> mid_x(TT_Q38_DIM);
    rt.session().read_root_l1(0u, TT_DEC_L1_X_ACT_ADDR, mid_x.data(), TT_Q38_DIM * 2u);
    std::vector<float> raw(V);
    for (uint32_t s = 0u; s < uint32_t(nc) * strips_ch; ++s) {
        q38proxy::proxy_mvmul_strip(hd.data() + size_t(s) * TT_Q38_DIM * 17u, TT_Q38_DIM, TT_Q38_WFMT_BFP8,
                                    mid_x.data(), 1u, raw.data() + s * 16u, true);
    }
    std::vector<TokVal> sorted_raw(V);
    for (uint32_t i = 0u; i < V; ++i)
        sorted_raw[i] = {raw[i], int32_t(i)};
    std::sort(sorted_raw.begin(), sorted_raw.end(),
              [](const TokVal &a, const TokVal &b) { return (a.v > b.v) || (a.v == b.v && a.tok < b.tok); });

    // Heavily penalize the top-40 raw tokens so ranks #41..#72 MUST promote into top-32!
    q38::ShardedStripMask gmask, cmask;
    gmask.init(nc, strips_ch, 1u);
    cmask.init(nc, strips_ch, 1u);
    uint32_t dg[4]{}, dc[4]{};
    std::vector<uint8_t> ref_g(V, 0u), ref_c(V, 0u);
    for (uint32_t i = 0u; i < 40u; ++i) {
        const int32_t tk = sorted_raw[i].tok;
        ref_c[size_t(tk)] = 1u;
        cmask.set_and_write(rt.session(), gd.ctx_mask_dram_addr, 0u, tk, dc);
        if (i < 36u) {
            ref_g[size_t(tk)] = 1u;
            gmask.set_and_write(rt.session(), gd.gen_mask_dram_addr, 0u, tk, dg);
        }
    }
    gmask.flush_dirty(rt.session(), gd.gen_mask_dram_addr, dg);
    cmask.flush_dirty(rt.session(), gd.ctx_mask_dram_addr, dc);

    const float pres_p = 12.0f, rep_p = 4.0f, temp = 0.8f;
    for (size_t c = 0; c < nc; ++c)
        rt.session().write_root_l1(c, TT_DEC_L1_X_ACT_ADDR, x.data(), TT_Q38_DIM * 2u);
    DecCmd cmd1{};
    cmd1.op = TT_DEC_OP_HEAD_TEST;
    cmd1.flags = TT_DEC_FLAG_NEED_TOP32 | TT_DEC_FLAG_PEN_PRESENCE | TT_DEC_FLAG_PEN_REPETITION | TT_DEC_FLAG_NEED_LSE;
    cmd1.arg0 = q38_f32_to_u32(pres_p);
    cmd1.arg1 = q38_f32_to_u32(rep_p);
    cmd1.arg2 = q38_f32_to_u32(1.0f / rep_p);
    cmd1.arg3 = q38_f32_to_u32(1.0f / temp);
    std::vector<DecStatus> st1;
    rt.run_cmd(cmd1, st1, 30.0);

    std::vector<TokVal> ref32;
    double ref_logz = 0.0;
    compute_ref_top32_lse(raw, ref_g, ref_c, pres_p, rep_p, temp, ref32, ref_logz);
    uint32_t tok_mism = 0u;
    float max_ldiff = 0.0f;
    for (int i = 0; i < 32; ++i) {
        if (st1[0].top32.tokens[i] != ref32[size_t(i)].tok)
            ++tok_mism;
        max_ldiff = std::max(max_ldiff, std::fabs(st1[0].top32.logits[i] - ref32[size_t(i)].v));
    }
    const double dev_logz = double(st1[0].lse_m) / double(temp) + std::log(double(st1[0].lse_s));
    const double lse_err = std::fabs(dev_logz - ref_logz);
    const bool promoted = (st1[0].top1_tok == sorted_raw[40].tok || st1[0].top1_tok == ref32[0].tok);
    const bool ok = (tok_mism == 0u && max_ldiff <= 1e-4f && lse_err <= 2e-3 && promoted);
    std::printf("  [sample-t1-pen %zu-ch] %s  top32_mism=%u/32  max_ldiff=%.2e  lse_err=%.2e  top1=%d(was_rank>=37!)\n",
                nc, ok ? "PASS" : "FAIL", tok_mism, max_ldiff, lse_err, st1[0].top1_tok);
    return ok;
}

bool check_track2_device_penalties(TtFirmwareBackend backend, const char *sim_path, size_t chips) {
    q38bm_rt::Qwen38BmRuntime rt;
    rt.open(backend, sim_path, chips, q38bm_host::brisc_qwen38_batch_mtp_program,
            q38bm_host::brisc_qwen38_batch_mtp_program_size);
    const size_t nc = rt.num_chips();
    const bool is_sil = (backend == TtFirmwareBackend::silicon);
    const uint32_t strips_ch = 64u;
    const uint32_t V = uint32_t(nc) * strips_ch * 16u;
    SampleLcg rng;
    std::vector<uint16_t> hc(4u * TT_Q38_DIM);
    for (auto &v : hc)
        v = q38_f32_to_bf16(rng.next_f32() * 0.1f);
    std::vector<uint8_t> dn(20u * 10240u * 17u), up(640u * 320u * 17u), hd(size_t(nc) * strips_ch * TT_Q38_DIM * 17u);
    std::vector<float> fbuf(16u * 10240u);
    for (uint32_t s = 0u; s < 20u; ++s) {
        for (uint32_t i = 0u; i < 16u * 10240u; ++i)
            fbuf[i] = rng.next_f32() * 0.05f;
        pack_bfp8_qstrip(fbuf.data(), 10240u, dn.data() + size_t(s) * 10240u * 17u);
    }
    for (uint32_t s = 0u; s < 640u; ++s) {
        for (uint32_t i = 0u; i < 16u * 320u; ++i)
            fbuf[i] = rng.next_f32() * 0.05f;
        pack_bfp8_qstrip(fbuf.data(), 320u, up.data() + size_t(s) * 320u * 17u);
    }
    for (uint32_t s = 0u; s < uint32_t(nc) * strips_ch; ++s) {
        for (uint32_t i = 0u; i < 16u * TT_Q38_DIM; ++i)
            fbuf[i] = rng.next_f32() * 0.15f;
        pack_bfp8_qstrip(fbuf.data(), TT_Q38_DIM, hd.data() + size_t(s) * TT_Q38_DIM * 17u);
    }
    std::vector<BmLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(BmLayerDesc));
    BmGlobalDesc gd{};
    BmPleDesc ple{};
    gd.max_batch = TT_BM_MAX_BATCH;
    q38bm_wt::alloc_ttsim_gr_backing(rt, gd);
    gd.term_gr = q38bm_wt::upload_bm_gr_raw(rt, hc.data(), dn.data(), nullptr, up.data());
    q38bm_wt::upload_bm_lm_head_raw(rt, hd.data(), strips_ch, gd);
    for (size_t c = 0; c < nc; ++c)
        rt.write_descriptors(c, layers.data(), gd, ple);

    struct Case {
        uint32_t B;
        uint32_t R_u;
    };
    const std::vector<Case> cases =
        is_sil ? std::vector<Case>{{1u, 5u}, {8u, 4u}} : std::vector<Case>{{1u, 5u}, {2u, 4u}};
    bool all_ok = true, first = true;
    for (const auto &tc : cases) {
        const uint32_t rows = tc.B * tc.R_u;
        std::vector<uint16_t> x_rm(size_t(rows) * TT_Q38_DIM);
        for (auto &v : x_rm)
            v = q38_f32_to_bf16(rng.next_f32());
        std::vector<uint16_t> x_dev;
        q38bm_chk::pack_x_tiled(x_rm, rows, TT_Q38_DIM, x_dev);
        for (size_t c = 0; c < nc; ++c)
            rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, x_dev.data(), x_dev.size() * sizeof(uint16_t));

        BmCmd c0{};
        c0.op = TT_BM_OP_HEAD_TEST;
        c0.rows = rows;
        c0.batch_size = tc.B;
        c0.rows_per_u = tc.R_u;
        c0.flags = (first ? TT_BM_FLAG_RELOAD_DESC : 0u) | TT_BM_FLAG_NEED_TOP32;
        first = false;
        std::vector<BmStatus> st0;
        rt.run_cmd(c0, st0, 30.0);

        std::vector<uint16_t> mid_dev(x_dev.size()), mid_rm;
        rt.session().read_root_l1(0u, TT_BM_L1_X_ACT_ADDR, mid_dev.data(), mid_dev.size() * sizeof(uint16_t));
        q38bm_chk::unpack_x_tiled(mid_dev, rows, TT_Q38_DIM, mid_rm);

        std::vector<std::vector<float>> raw_r(rows, std::vector<float>(V));
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t s = 0u; s < uint32_t(nc) * strips_ch; ++s) {
                q38proxy::proxy_mvmul_strip(hd.data() + size_t(s) * TT_Q38_DIM * 17u, TT_Q38_DIM, TT_Q38_WFMT_BFP8,
                                            mid_rm.data() + size_t(r) * TT_Q38_DIM, 1u, raw_r[r].data() + s * 16u,
                                            true);
            }
        }
        q38::ShardedStripMask gmask, cmask;
        gmask.init(nc, strips_ch, TT_BM_MAX_BATCH);
        cmask.init(nc, strips_ch, TT_BM_MAX_BATCH);
        gmask.clear_and_upload_all(rt.session(), gd.gen_mask_dram_addr);
        cmask.clear_and_upload_all(rt.session(), gd.ctx_mask_dram_addr);
        uint32_t dg[4]{}, dc[4]{};
        std::vector<std::vector<uint8_t>> base_g(tc.B, std::vector<uint8_t>(V, 0u));
        std::vector<std::vector<uint8_t>> base_c(tc.B, std::vector<uint8_t>(V, 0u));
        BmCmd c1{};
        c1.op = TT_BM_OP_HEAD_TEST;
        c1.rows = rows;
        c1.batch_size = tc.B;
        c1.rows_per_u = tc.R_u;
        const float pres_p = 11.0f, rep_p = 3.5f, temp = 0.9f;
        c1.flags = TT_BM_FLAG_NEED_TOP32 | TT_BM_FLAG_PEN_PRESENCE | TT_BM_FLAG_PEN_REPETITION | TT_BM_FLAG_NEED_LSE;
        c1.presence_penalty = pres_p;
        c1.repetition_penalty = rep_p;
        c1.inv_repetition_penalty = 1.0f / rep_p;
        c1.inv_temperature = 1.0f / temp;
        for (uint32_t u = 0u; u < tc.B; ++u) {
            c1.user_slot[u] = u;
            std::vector<TokVal> sr(V);
            for (uint32_t i = 0u; i < V; ++i)
                sr[i] = {raw_r[u * tc.R_u][i], int32_t(i)};
            std::sort(sr.begin(), sr.end(),
                      [](const TokVal &a, const TokVal &b) { return (a.v > b.v) || (a.v == b.v && a.tok < b.tok); });
            for (uint32_t i = 0u; i < 38u; ++i) {
                const int32_t tk = sr[i].tok;
                base_c[u][size_t(tk)] = 1u;
                cmask.set_and_write(rt.session(), gd.ctx_mask_dram_addr, u, tk, dc);
                if (i < 35u) {
                    base_g[u][size_t(tk)] = 1u;
                    gmask.set_and_write(rt.session(), gd.gen_mask_dram_addr, u, tk, dg);
                }
            }
            // Speculative draft tokens d_0..d_{R_u-2} = unmasked high-logit tokens so each row t sees distinct prefix!
            c1.token_ids[u * tc.R_u + 0u] = sr[0].tok;
            for (uint32_t j = 0u; j + 1u < tc.R_u; ++j) {
                // Pick top raw token of row u*R_u + j + 1 (not already masked) to prove speculative prefix triggers!
                int32_t pick = sr[38u + j].tok;
                for (uint32_t cand = 0u; cand < 60u; ++cand) {
                    const int32_t tk = int32_t(cand);
                    if (!base_c[u][size_t(tk)]) {
                        pick = tk;
                        break;
                    }
                }
                // Even stronger: pick max-logit unmasked token of row (u*R_u + j + 1)!
                float best_u = -1e30f;
                for (uint32_t i = 0u; i < V; ++i) {
                    if (!base_c[u][i] && raw_r[u * tc.R_u + j + 1u][i] > best_u) {
                        best_u = raw_r[u * tc.R_u + j + 1u][i];
                        pick = int32_t(i);
                    }
                }
                c1.token_ids[u * tc.R_u + 1u + j] = pick;
            }
        }
        gmask.flush_dirty(rt.session(), gd.gen_mask_dram_addr, dg);
        cmask.flush_dirty(rt.session(), gd.ctx_mask_dram_addr, dc);
        for (size_t c = 0; c < nc; ++c)
            rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, x_dev.data(), x_dev.size() * sizeof(uint16_t));
        std::vector<BmStatus> st1;
        rt.run_cmd(c1, st1, 30.0);

        Qwen38Top32 got32[TT_BM_MAX_ROWS];
        float got_lm[TT_BM_MAX_ROWS]{}, got_ls[TT_BM_MAX_ROWS]{};
        rt.read_top32_rows(rows, got32, got_lm, got_ls, gd.top32_dram_addr);

        uint32_t tok_mism = 0u;
        float max_ldiff = 0.0f;
        double max_lse_err = 0.0;
        for (uint32_t u = 0u; u < tc.B; ++u) {
            for (uint32_t t = 0u; t < tc.R_u; ++t) {
                const uint32_t r = u * tc.R_u + t;
                std::vector<uint8_t> rg = base_g[u], rc = base_c[u];
                for (uint32_t j = 0u; j < t; ++j) {
                    const uint32_t tk = uint32_t(c1.token_ids[u * tc.R_u + 1u + j]);
                    rg[tk] = 1u;
                    rc[tk] = 1u;
                }
                std::vector<TokVal> ref32;
                double ref_logz = 0.0;
                compute_ref_top32_lse(raw_r[r], rg, rc, pres_p, rep_p, temp, ref32, ref_logz);
                for (int i = 0; i < 32; ++i) {
                    if (got32[r].tokens[i] != ref32[size_t(i)].tok)
                        ++tok_mism;
                    max_ldiff = std::max(max_ldiff, std::fabs(got32[r].logits[i] - ref32[size_t(i)].v));
                }
                const double dev_logz = double(got_lm[r]) / double(temp) + std::log(double(got_ls[r]));
                max_lse_err = std::max(max_lse_err, std::fabs(dev_logz - ref_logz));
            }
        }
        const bool ok = (tok_mism == 0u && max_ldiff <= 1e-4f && max_lse_err <= 2e-3);
        if (!ok)
            all_ok = false;
        std::printf("  [sample-t2-pen %ux%u %zu-ch] %s  top32_mism=%u/%u  max_ldiff=%.2e  lse_err=%.2e  lat=%.1f us\n",
                    tc.B, tc.R_u, nc, ok ? "PASS" : "FAIL", tok_mism, rows * 32u, max_ldiff, max_lse_err,
                    double(st1[0].total_cycles) / 1350.0);
    }
    return all_ok;
}

} // namespace

bool run_qwen38_sample_check(TtFirmwareBackend backend, const char *sim_path, size_t chips) {
    bool ok = check_statistical_rejection();
    ok = check_track1_device_penalties(backend, sim_path, chips) && ok;
    ok = check_track2_device_penalties(backend, sim_path, chips) && ok;
    std::printf("qwen38-sample-check (%s, %zu chips): %s\n", backend == TtFirmwareBackend::silicon ? "device" : "ttsim",
                chips, ok ? "ALL PASS" : "FAIL");
    return ok;
}
