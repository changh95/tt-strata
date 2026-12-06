// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Track 6 `qwen38-grammar-check`: proves bit-exact on-device `ShardedStripMask` grammar allow-masks
// on Track 1 (`B=1` sparse + `<32` tokens + penalties + LSE) and Track 2/4 (`1x5` MTP-4 & `8x4` MTP-3
// with heterogeneous constrained + unconstrained users, both Top-1 greedy and Top-32 + LSE!).
#include "qwen38_grammar_check.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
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
#include "qwen38_grammar_mask.h"
#include "qwen38_grammar_tools.h"
#include "qwen38_math.h"
#include "qwen38_proxy.h"
#include "qwen38_strip_mask.h"
#include "requant.h"

namespace {

struct GramLcg {
    uint64_t s = 0x5EED600DF00DCAFEull;
    uint32_t next_u32() { s = s * 6364136223846793005ull + 1442695040888963407ull; return uint32_t(s >> 32); }
    float next_f32() { return (float(int32_t(next_u32()) >> 8) / 8388608.0f) * 0.5f; }
};

struct TokVal { float v; int32_t tok; };

void ref_gram_top32_lse(const std::vector<float> &raw, const std::vector<uint8_t> *allow,
                        const std::vector<uint8_t> &gen_m, float pres_p, float temp, std::vector<TokVal> &out32,
                        double &out_logz) {
    const size_t V = raw.size();
    std::vector<TokVal> tv;
    tv.reserve(V);
    float max_v = -1e30f;
    for (size_t i = 0u; i < V; ++i) {
        if (allow && !(*allow)[i]) continue;
        float l = raw[i] - (gen_m[i] ? pres_p : 0.0f);
        tv.push_back({l, int32_t(i)});
        if (l > max_v) max_v = l;
    }
    double sum_e = 0.0;
    const double inv_t = 1.0 / double(temp);
    for (const auto &x : tv) sum_e += std::exp((double(x.v) - double(max_v)) * inv_t);
    out_logz = double(max_v) * inv_t + std::log(sum_e);
    std::sort(tv.begin(), tv.end(),
              [](const TokVal &a, const TokVal &b) { return (a.v > b.v) || (a.v == b.v && a.tok < b.tok); });
    out32.assign(32u, TokVal{-1e30f, 0x7FFFFFFF});
    for (size_t i = 0u; i < std::min<size_t>(32u, tv.size()); ++i) out32[i] = tv[i];
}

void build_synth_head(size_t nc, uint32_t strips_ch, GramLcg &rng, std::vector<uint16_t> &hc, std::vector<uint8_t> &dn,
                      std::vector<uint8_t> &up, std::vector<uint8_t> &hd) {
    hc.resize(4u * TT_Q38_DIM);
    for (auto &v : hc) v = q38_f32_to_bf16(rng.next_f32() * 0.1f);
    dn.resize(20u * 10240u * 17u);
    up.resize(640u * 320u * 17u);
    hd.resize(size_t(nc) * strips_ch * TT_Q38_DIM * 17u);
    std::vector<float> fbuf(16u * 10240u);
    for (uint32_t s = 0u; s < 20u; ++s) {
        for (uint32_t i = 0u; i < 16u * 10240u; ++i) fbuf[i] = rng.next_f32() * 0.05f;
        pack_bfp8_qstrip(fbuf.data(), 10240u, dn.data() + size_t(s) * 10240u * 17u);
    }
    for (uint32_t s = 0u; s < 640u; ++s) {
        for (uint32_t i = 0u; i < 16u * 320u; ++i) fbuf[i] = rng.next_f32() * 0.05f;
        pack_bfp8_qstrip(fbuf.data(), 320u, up.data() + size_t(s) * 320u * 17u);
    }
    for (uint32_t s = 0u; s < uint32_t(nc) * strips_ch; ++s) {
        for (uint32_t i = 0u; i < 16u * TT_Q38_DIM; ++i) fbuf[i] = rng.next_f32() * 0.15f;
        pack_bfp8_qstrip(fbuf.data(), TT_Q38_DIM, hd.data() + size_t(s) * TT_Q38_DIM * 17u);
    }
}

bool check_t1_grammar(TtFirmwareBackend backend, const char *sim_path, size_t chips) {
    q38dec_rt::Qwen38DecRuntime rt;
    rt.open(backend, sim_path, chips, q38dec_host::brisc_qwen38_decode_program,
            q38dec_host::brisc_qwen38_decode_program_size);
    const size_t nc = rt.num_chips();
    const uint32_t strips_ch = 64u, V = uint32_t(nc) * strips_ch * 16u;
    GramLcg rng;
    std::vector<uint16_t> hc, x(TT_Q38_DIM);
    std::vector<uint8_t> dn, up, hd;
    build_synth_head(nc, strips_ch, rng, hc, dn, up, hd);
    for (auto &v : x) v = q38_f32_to_bf16(rng.next_f32());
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
    DecCmd c0{}; c0.op = TT_DEC_OP_HEAD_TEST; c0.flags = TT_DEC_FLAG_RELOAD_DESC | TT_DEC_FLAG_NEED_TOP32;
    std::vector<DecStatus> st0; rt.run_cmd(c0, st0, 30.0);
    std::vector<uint16_t> mid_x(TT_Q38_DIM);
    rt.session().read_root_l1(0u, TT_DEC_L1_X_ACT_ADDR, mid_x.data(), TT_Q38_DIM * 2u);
    std::vector<float> raw(V);
    for (uint32_t s = 0u; s < uint32_t(nc) * strips_ch; ++s)
        q38proxy::proxy_mvmul_strip(hd.data() + size_t(s) * TT_Q38_DIM * 17u, TT_Q38_DIM, TT_Q38_WFMT_BFP8,
                                    mid_x.data(), 1u, raw.data() + s * 16u, true);
    std::vector<TokVal> sr(V);
    for (uint32_t i = 0u; i < V; ++i) sr[i] = {raw[i], int32_t(i)};
    std::sort(sr.begin(), sr.end(), [](const TokVal &a, const TokVal &b) { return a.v > b.v; });

    bool ok_all = true;
    for (uint32_t n_allow : {200u, 5u}) {
        q38::ShardedStripMask amask, gmask;
        amask.init(nc, strips_ch, 1u); gmask.init(nc, strips_ch, 1u);
        std::vector<uint8_t> allow(V, 0u), gen_m(V, 0u);
        uint32_t c_o, ch_o, off_o, u32_o;
        for (uint32_t k = 0u; k < n_allow; ++k) {
            const int32_t tk = sr[50u + k * 3u].tok; // Exclude top-50 raw tokens!
            allow[size_t(tk)] = 1u;
            amask.set_bit(0u, tk, c_o, ch_o, off_o, u32_o);
            if ((k & 1u) == 0u) { gen_m[size_t(tk)] = 1u; gmask.set_bit(0u, tk, c_o, ch_o, off_o, u32_o); }
        }
        amask.upload_slot(rt.session(), gd.grammar_mask_dram_addr, 0u);
        gmask.upload_slot(rt.session(), gd.gen_mask_dram_addr, 0u);
        for (size_t c = 0; c < nc; ++c)
            rt.session().write_root_l1(c, TT_DEC_L1_X_ACT_ADDR, x.data(), TT_Q38_DIM * 2u);
        const float pres_p = 3.0f, temp = 0.75f;
        DecCmd c1{}; c1.op = TT_DEC_OP_HEAD_TEST;
        c1.flags = TT_DEC_FLAG_NEED_TOP32 | TT_DEC_FLAG_PEN_PRESENCE | TT_DEC_FLAG_NEED_LSE | TT_DEC_FLAG_GRAMMAR_MASK;
        c1.arg0 = q38_f32_to_u32(pres_p); c1.arg1 = q38_f32_to_u32(1.0f); c1.arg2 = q38_f32_to_u32(1.0f);
        c1.arg3 = q38_f32_to_u32(1.0f / temp);
        std::vector<DecStatus> st1; rt.run_cmd(c1, st1, 30.0);
        std::vector<TokVal> ref32; double ref_lz = 0.0;
        ref_gram_top32_lse(raw, &allow, gen_m, pres_p, temp, ref32, ref_lz);
        uint32_t mism = 0u; float max_d = 0.0f;
        for (int i = 0; i < 32; ++i) {
            if (st1[0].top32.tokens[i] != ref32[size_t(i)].tok) ++mism;
            max_d = std::max(max_d, std::fabs(st1[0].top32.logits[i] - ref32[size_t(i)].v));
        }
        const double dev_lz = double(st1[0].lse_m) / double(temp) + std::log(double(st1[0].lse_s));
        const double lse_err = std::fabs(dev_lz - ref_lz);
        const bool ok = (mism == 0u && max_d <= 1e-4f && lse_err <= 2e-3 && st1[0].top1_tok == ref32[0].tok);
        if (!ok) ok_all = false;
        std::printf("  [gram-t1 allow=%3u %zu-ch] %s  mism=%u/32  max_d=%.2e  lse_err=%.2e  top1=%d\n",
                    n_allow, nc, ok ? "PASS" : "FAIL", mism, max_d, lse_err, st1[0].top1_tok);
    }
    return ok_all;
}

bool check_t2_grammar(TtFirmwareBackend backend, const char *sim_path, size_t chips) {
    q38bm_rt::Qwen38BmRuntime rt;
    rt.open(backend, sim_path, chips, q38bm_host::brisc_qwen38_batch_mtp_program,
            q38bm_host::brisc_qwen38_batch_mtp_program_size);
    const size_t nc = rt.num_chips();
    const bool is_sil = (backend == TtFirmwareBackend::silicon);
    // Audit H4: Use strips_ch=384 on 112-helper silicon (count=3..4/helper -> exercises i=0, 1, >=2 heap sift-down!)
    const uint32_t strips_ch = is_sil ? 384u : 64u, V = uint32_t(nc) * strips_ch * 16u;
    GramLcg rng;
    std::vector<uint16_t> hc; std::vector<uint8_t> dn, up, hd;
    build_synth_head(nc, strips_ch, rng, hc, dn, up, hd);
    std::vector<BmLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(BmLayerDesc));
    BmGlobalDesc gd{}; BmPleDesc ple{};
    gd.max_batch = TT_BM_MAX_BATCH;
    q38bm_wt::alloc_ttsim_gr_backing(rt, gd);
    gd.term_gr = q38bm_wt::upload_bm_gr_raw(rt, hc.data(), dn.data(), nullptr, up.data());
    q38bm_wt::upload_bm_lm_head_raw(rt, hd.data(), strips_ch, gd);
    for (size_t c = 0; c < nc; ++c) rt.write_descriptors(c, layers.data(), gd, ple);

    struct Case { uint32_t B, R_u; };
    const std::vector<Case> cases = is_sil ? std::vector<Case>{{1u, 5u}, {8u, 4u}} : std::vector<Case>{{1u, 5u}, {2u, 4u}};
    bool ok_all = true, first = true;
    for (const auto &tc : cases) {
        const uint32_t rows = tc.B * tc.R_u;
        std::vector<uint16_t> x_rm(size_t(rows) * TT_Q38_DIM), x_dev;
        for (auto &v : x_rm) v = q38_f32_to_bf16(rng.next_f32());
        q38bm_chk::pack_x_tiled(x_rm, rows, TT_Q38_DIM, x_dev);
        for (size_t c = 0; c < nc; ++c)
            rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, x_dev.data(), x_dev.size() * 2u);
        BmCmd c0{}; c0.op = TT_BM_OP_HEAD_TEST; c0.rows = rows; c0.batch_size = tc.B; c0.rows_per_u = tc.R_u;
        c0.flags = (first ? TT_BM_FLAG_RELOAD_DESC : 0u) | TT_BM_FLAG_NEED_TOP32; first = false;
        std::vector<BmStatus> st0; rt.run_cmd(c0, st0, 30.0);
        std::vector<uint16_t> mid_dev(x_dev.size()), mid_rm;
        rt.session().read_root_l1(0u, TT_BM_L1_X_ACT_ADDR, mid_dev.data(), mid_dev.size() * 2u);
        q38bm_chk::unpack_x_tiled(mid_dev, rows, TT_Q38_DIM, mid_rm);

        std::vector<std::vector<float>> raw_r(rows, std::vector<float>(V));
        for (uint32_t r = 0u; r < rows; ++r)
            for (uint32_t s = 0u; s < uint32_t(nc) * strips_ch; ++s)
                q38proxy::proxy_mvmul_strip(hd.data() + size_t(s) * TT_Q38_DIM * 17u, TT_Q38_DIM, TT_Q38_WFMT_BFP8,
                                            mid_rm.data() + size_t(r) * TT_Q38_DIM, 1u, raw_r[r].data() + s * 16u, true);

        q38::ShardedStripMask amask, gmask;
        amask.init(nc, strips_ch, TT_BM_MAX_ROWS); gmask.init(nc, strips_ch, TT_BM_MAX_BATCH);
        gmask.clear_and_upload_all(rt.session(), gd.gen_mask_dram_addr);
        std::vector<std::vector<uint8_t>> allow_r(rows), gen_u(tc.B, std::vector<uint8_t>(V, 0u));
        uint32_t gram_rmask = 0u;
        uint32_t c_o, ch_o, off_o, u32_o;
        for (uint32_t u = 0u; u < tc.B; ++u) {
            const bool constrained = (tc.B == 1u) || ((u & 1u) == 0u); // Heterogeneous: even users constrained, odd unconstrained!
            for (uint32_t t = 0u; t < tc.R_u; ++t) {
                const uint32_t r = u * tc.R_u + t;
                if (!constrained) continue;
                gram_rmask |= (1u << r);
                allow_r[r].assign(V, 0u);
                std::vector<TokVal> sr(V);
                for (uint32_t i = 0u; i < V; ++i) sr[i] = {raw_r[r][i], int32_t(i)};
                std::sort(sr.begin(), sr.end(), [](const TokVal &a, const TokVal &b) { return a.v > b.v; });
                const uint32_t na = (t == 2u) ? 4u : (60u + t * 15u); // Row t==2 tests <32 allowed tokens!
                for (uint32_t k = 0u; k < na; ++k) {
                    const int32_t tk = sr[40u + k * 2u].tok;
                    allow_r[r][size_t(tk)] = 1u;
                    amask.set_bit(r, tk, c_o, ch_o, off_o, u32_o);
                    if (t == 0u && (k & 1u) == 0u) {
                        gen_u[u][size_t(tk)] = 1u;
                        gmask.set_bit(u, tk, c_o, ch_o, off_o, u32_o);
                    }
                }
                amask.upload_slot(rt.session(), gd.grammar_mask_dram_addr, r);
            }
            if (constrained) gmask.upload_slot(rt.session(), gd.gen_mask_dram_addr, u);
        }
        const float pres_p = 2.5f, temp = 0.85f;
        // Audit H4: Test BOTH grammar-only fast path (with_pen=false -> bm_head_scan_top1_gram!) AND combined grammar+pen!
        for (bool with_pen : {false, true}) {
            for (bool want_top32 : {false, true}) {
                for (size_t c = 0; c < nc; ++c)
                    rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, x_dev.data(), x_dev.size() * 2u);
                BmCmd c1{}; c1.op = TT_BM_OP_HEAD_TEST; c1.rows = rows; c1.batch_size = tc.B; c1.rows_per_u = tc.R_u;
                for (uint32_t r = 0u; r < TT_BM_MAX_ROWS; ++r) c1.token_ids[r] = -1;
                c1.flags = TT_BM_FLAG_GRAMMAR_MASK | (with_pen ? TT_BM_FLAG_PEN_PRESENCE : 0u) |
                           (want_top32 ? (TT_BM_FLAG_NEED_TOP32 | TT_BM_FLAG_NEED_LSE) : 0u);
                c1.grammar_row_mask = gram_rmask;
                c1.presence_penalty = with_pen ? pres_p : 0.0f;
                c1.inv_temperature = 1.0f / temp;
                for (uint32_t u = 0u; u < tc.B; ++u) c1.user_slot[u] = u;
                std::vector<BmStatus> st1; rt.run_cmd(c1, st1, 30.0);
                Qwen38Top32 got32[TT_BM_MAX_ROWS]; float glm[TT_BM_MAX_ROWS]{}, gls[TT_BM_MAX_ROWS]{};
                if (want_top32) rt.read_top32_rows(rows, got32, glm, gls, gd.top32_dram_addr);
                uint32_t mism = 0u; float max_d = 0.0f; double max_le = 0.0;
                for (uint32_t r = 0u; r < rows; ++r) {
                    const uint32_t u = r / tc.R_u;
                    std::vector<TokVal> ref32; double ref_lz = 0.0;
                    const auto *ap = ((gram_rmask & (1u << r)) != 0u) ? &allow_r[r] : nullptr;
                    ref_gram_top32_lse(raw_r[r], ap, gen_u[u], with_pen ? pres_p : 0.0f, temp, ref32, ref_lz);
                    if (!want_top32) {
                        if (st1[0].top1_tok[r] != ref32[0].tok) ++mism;
                        max_d = std::max(max_d, std::fabs(st1[0].top1_logit[r] - ref32[0].v));
                    } else {
                        for (int i = 0; i < 32; ++i) {
                            if (got32[r].tokens[i] != ref32[size_t(i)].tok) ++mism;
                            max_d = std::max(max_d, std::fabs(got32[r].logits[i] - ref32[size_t(i)].v));
                        }
                        const double dev_lz = double(glm[r]) / double(temp) + std::log(double(gls[r]));
                        max_le = std::max(max_le, std::fabs(dev_lz - ref_lz));
                    }
                }
                const bool ok = (mism == 0u && max_d <= 1e-4f && max_le <= 2e-3);
                if (!ok) ok_all = false;
                std::printf("  [gram-t2 %ux%u %-5s %-4s %zu-ch] %s  mism=%u/%u  max_d=%.2e  lse_err=%.2e  lat=%.1f us\n",
                            tc.B, tc.R_u, want_top32 ? "top32" : "top1", with_pen ? "+pen" : "only", nc,
                            ok ? "PASS" : "FAIL", mism, want_top32 ? (rows * 32u) : rows, max_d, max_le,
                            double(st1[0].total_cycles) / 1350.0);
            }
        }
    }
    return ok_all;
}

bool check_real_vocab_latency() {
    const char *home = std::getenv("HOME");
    const std::string tpath = home ? (std::string(home) + "/weights/qwen38-flash-next/tokenizer.json") : "";
    if (tpath.empty() || !std::filesystem::exists(tpath)) {
        std::printf("  [gram-real-vocab 248K] SKIP (tokenizer.json not found)\n");
        return true;
    }
    q38tok::HfBpeTokenizer tok;
    tok.load(tpath);
    const auto tb0 = std::chrono::steady_clock::now();
    q38gram::VocabGrammarIndex vidx;
    vidx.build_from_hf(tok, 4u, 3880u);
    const double build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();

    const Json sc = parse_json(R"({
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "country": {"type": "string"},
            "temp_c": {"type": "number"},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 4},
            "valid": {"type": "boolean"}
        },
        "required": ["city", "country", "temp_c", "tags", "valid"],
        "additionalProperties": false
    })");
    const auto ids = tok.encode(R"({"city": "Zurich", "country": "Switzerland", "temp_c": 14.5, "tags": ["alpine", "lake"], "valid": true}<|im_end|>)");
    auto st = q38gram::GrammarState::make_initial(q38gram::compile_json_schema(sc, false));
    std::vector<uint16_t> mask(vidx.mask_u16_count(), 0u);
    const auto t0 = std::chrono::steady_clock::now();
    for (int32_t tid : ids) {
        q38gram::compute_allow_mask(vidx, st, mask.data());
        if (!vidx.get_mask_bit_raw(mask.data(), tid) || !q38gram::step_grammar_token(vidx, st, tid)) {
            std::printf("  [gram-real-vocab] FAIL rejected valid token %d (%s)\n", tid, tok.token_piece(tid).c_str());
            return false;
        }
    }
    const double avg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / double(ids.size());
    const bool ok = (st.phase == q38gram::ThinkPhase::Done && avg_ms < 0.5);
    std::printf("  [gram-real-vocab 248K] %s  index_build=%.1f ms  steps=%zu  avg_mask=%.3f ms/step\n",
                ok ? "PASS" : "FAIL", build_ms, ids.size(), avg_ms);
    return ok;
}

} // namespace

bool run_qwen38_grammar_check(TtFirmwareBackend backend, const char *sim_path, size_t chips) {
    bool ok = check_real_vocab_latency();
    ok = check_t1_grammar(backend, sim_path, chips) && ok;
    ok = check_t2_grammar(backend, sim_path, chips) && ok;
    std::printf("qwen38-grammar-check (%s, %zu chips): %s\n", backend == TtFirmwareBackend::silicon ? "device" : "ttsim",
                chips, ok ? "ALL PASS" : "FAIL");
    return ok;
}
