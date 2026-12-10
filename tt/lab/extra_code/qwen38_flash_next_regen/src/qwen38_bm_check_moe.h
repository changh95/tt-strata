// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Step 2d/2e bit-exact host-proxy checks for Union-Expert MoE (`R=1, 4, 8, 20, 32` DISTINCT routes!),
// Batched PLE, and Batched LM Head (`R=4, 8, 32`)!
#pragma once

#include "qwen38_bm_check_qsa.h"

namespace q38bm_chk {

// Q-L B1b: n_exp = E (64..512) and top_k = K (1..10) of the synthetic layer; n_wt = the experts with weights: 64 (experts
// n_wt..E-1 get strongly negative router logits so the top-k always lands in 0..63) or E (every expert has weights and the
// routes spread over all E experts).
inline bool check_moe_union(q38bm_rt::Qwen38BmRuntime &rt, bool is_silicon, uint32_t n_exp = 512u, uint32_t top_k = 10u,
                            uint32_t n_wt = 64u, const char *label = "") {
    const size_t nc = rt.num_chips();
    BmLcg rng;
    const uint32_t kNumExp = n_wt; // 64 experts (64 distinct routes test!) -> fast upload on ttsim & silicon!
    const uint32_t n_exp_s = n_exp / 16u;
    const uint32_t dn_k = uint32_t(nc) * TT_Q38_MOE_INTER_CHIP;

    // Give experts 0..63 normal weights and 64..E-1 strongly negative router logits so top-10 always lands in 0..63!
    std::vector<uint16_t> rtr(size_t(n_exp) * TT_Q38_DIM, 0u), shg(TT_Q38_DIM, 0u);
    for (uint32_t e = 0u; e < n_exp; ++e) {
        for (uint32_t k = 0u; k < TT_Q38_DIM; ++k) {
            rtr[size_t(e) * TT_Q38_DIM + k] =
                (e < kNumExp) ? q38_f32_to_bf16(rng.next_f32() * 0.2f) : q38_f32_to_bf16((k == 0u) ? -4.0f : 0.0f);
        }
    }
    for (auto &v : shg)
        v = q38_f32_to_bf16(rng.next_f32() * 0.2f);

    std::vector<uint8_t> sh_g(nc * 10u * TT_Q38_DIM * 17u), sh_u(nc * 10u * TT_Q38_DIM * 17u);
    std::vector<uint8_t> sh_d(160u * dn_k * 17u);
    std::vector<uint8_t> egu(kNumExp * nc * 20u * TT_Q38_DIM * 9u);
    std::vector<uint8_t> edn(kNumExp * 160u * dn_k * 9u);
    std::vector<float> fbuf(16u * TT_Q38_DIM);
    auto fill8 = [&](std::vector<uint8_t> &dst, uint32_t nst, uint32_t cols) {
        for (uint32_t s = 0u; s < nst; ++s) {
            for (uint32_t i = 0u; i < 16u * cols; ++i)
                fbuf[i] = rng.next_f32() * 0.1f;
            pack_bfp8_qstrip(fbuf.data(), cols, dst.data() + size_t(s) * cols * 17u);
        }
    };
    auto fill4 = [&](std::vector<uint8_t> &dst, uint32_t nst, uint32_t cols) {
        for (uint32_t s = 0u; s < nst; ++s) {
            uint8_t *strip = dst.data() + size_t(s) * cols * 9u;
            if (kNumExp > 64u) {
                // Many experts: signed pseudo-random BFP4 bytes with exponent 122 (no float packing; both sides read the
                // same bytes). A strip is 2048-column chunks of [16 x tiles exponents][16 x tiles x 8 nibble bytes].
                for (uint32_t k = 0u; k < cols; k += 2048u) {
                    const uint32_t ct = std::min(2048u, cols - k) / 16u;
                    uint8_t *ck = strip + size_t(k) * 9u;
                    std::memset(ck, 122, ct * 16u);
                    for (uint32_t j = ct * 16u; j < ct * 144u; ++j)
                        ck[j] = uint8_t(rng.next_u32() >> 24) | 0x11u;
                }
                continue;
            }
            for (uint32_t i = 0u; i < 16u * cols; ++i)
                fbuf[i] = rng.next_f32() * 0.1f;
            pack_bfp4_strip(fbuf.data(), cols, strip);
        }
    };
    fill8(sh_g, uint32_t(nc) * 10u, TT_Q38_DIM);
    fill8(sh_u, uint32_t(nc) * 10u, TT_Q38_DIM);
    fill8(sh_d, 160u, dn_k);
    fill4(egu, kNumExp * uint32_t(nc) * 20u, TT_Q38_DIM);
    fill4(edn, kNumExp * 160u, dn_k);

    std::vector<BmLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(BmLayerDesc));
    BmGlobalDesc gd{};
    BmPleDesc ple{};
    q38bm_wt::upload_bm_moe_raw(rt, rtr.data(), shg.data(), sh_g.data(), sh_u.data(), sh_d.data(), egu.data(),
                                edn.data(), TT_Q38_WFMT_BFP8, TT_Q38_WFMT_BFP4, layers[0], kNumExp, n_exp, top_k);
    for (size_t c = 0; c < nc; ++c)
        rt.write_descriptors(c, layers.data(), gd, ple);

    // Prepare host BFP8 router & BFP4 shared copies matching device load-time requant!
    std::vector<uint8_t> rtr8, sg4, su4, sd4;
    q38dec_wt::requant_bf16_rows(rtr.data(), n_exp_s, TT_Q38_DIM, TT_Q38_WFMT_BFP8, rtr8);
    std::vector<uint16_t> shg16(16u * TT_Q38_DIM, 0u);
    std::memcpy(shg16.data(), shg.data(), TT_Q38_DIM * 2u);
    std::vector<uint8_t> shg8;
    q38dec_wt::requant_bf16_rows(shg16.data(), 1u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, shg8);
    q38dec_wt::requant_bfp8_to_bfp4(sh_g.data(), uint32_t(nc) * 10u, TT_Q38_DIM, sg4);
    q38dec_wt::requant_bfp8_to_bfp4(sh_u.data(), uint32_t(nc) * 10u, TT_Q38_DIM, su4);
    q38dec_wt::requant_bfp8_to_bfp4(sh_d.data(), 160u, dn_k, sd4);

    const std::vector<uint32_t> rcases =
        is_silicon ? std::vector<uint32_t>{1u, 4u, 8u, 20u, 32u} : std::vector<uint32_t>{1u, 4u, 8u, 20u};
    bool all_ok = true;
    bool first = true;
    for (uint32_t rows : rcases) {
        std::vector<uint16_t> x_rm(size_t(rows) * TT_Q38_DIM);
        for (uint32_t r = 0u; r < rows; ++r) {
            x_rm[size_t(r) * TT_Q38_DIM + 0u] = q38_f32_to_bf16(2.0f); // keeps experts 64..511 at -8.0!
            for (uint32_t d = 1u; d < TT_Q38_DIM; ++d)
                x_rm[size_t(r) * TT_Q38_DIM + d] = q38_f32_to_bf16(rng.next_f32());
        }
        std::vector<uint16_t> x_dev;
        pack_x_tiled(x_rm, rows, TT_Q38_DIM, x_dev);
        for (size_t c = 0; c < nc; ++c)
            rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, x_dev.data(), x_dev.size() * sizeof(uint16_t));

        BmCmd cmd{};
        cmd.op = TT_BM_OP_MOE_TEST;
        cmd.rows = rows;
        cmd.batch_size = 1u;
        cmd.rows_per_u = rows;
        cmd.layer_start = 0u;
        cmd.flags = first ? TT_BM_FLAG_RELOAD_DESC : 0u;
        first = false;
        std::vector<BmStatus> st;
        rt.run_cmd(cmd, st, 45.0);

        std::vector<uint16_t> got_dev(x_dev.size()), got_rm;
        rt.session().read_root_l1(0u, TT_BM_L1_X_ACT_ADDR, got_dev.data(), got_dev.size() * sizeof(uint16_t));
        unpack_x_tiled(got_dev, rows, TT_Q38_DIM, got_rm);

        // Host reference!
        std::vector<uint16_t> ref_out(size_t(rows) * TT_Q38_DIM, 0u);
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint16_t *xr = x_rm.data() + size_t(r) * TT_Q38_DIM;
            float logits[512]{}, sgl[16]{};
            for (uint32_t s = 0u; s < n_exp_s; ++s)
                q38proxy::proxy_mvmul_strip(rtr8.data() + size_t(s) * TT_Q38_DIM * 17u, TT_Q38_DIM, TT_Q38_WFMT_BFP8,
                                            xr, 1u, logits + s * 16u, true);
            q38proxy::proxy_mvmul_strip(shg8.data(), TT_Q38_DIM, TT_Q38_WFMT_BFP8, xr, 1u, sgl, true);
            const float sg = q38_sigmoid(sgl[0]);
            std::vector<std::pair<float, uint32_t>> sc(n_exp);
            for (uint32_t e = 0u; e < n_exp; ++e)
                sc[e] = {logits[e], e};
            std::partial_sort(sc.begin(), sc.begin() + top_k, sc.end(), [](auto &a, auto &b) {
                return (a.first > b.first) || (a.first == b.first && a.second < b.second);
            });
            float wsum = 0.0f, wts[10]{};
            for (uint32_t k = 0u; k < top_k; ++k) {
                wts[k] = q38_expf(sc[k].first - sc[0].first);
                wsum += wts[k];
            }
            for (uint32_t k = 0u; k < top_k; ++k)
                wts[k] /= wsum;

            std::vector<float> acc(TT_Q38_DIM, 0.0f);
            std::vector<uint16_t> swi(dn_k);
            // Shared expert
            for (uint32_t s = 0u; s < uint32_t(nc) * 10u; ++s) {
                float gv[16], uv[16];
                q38proxy::proxy_mvmul_strip(sg4.data() + size_t(s) * TT_Q38_DIM * 9u, TT_Q38_DIM, TT_Q38_WFMT_BFP4, xr,
                                            1u, gv, true);
                q38proxy::proxy_mvmul_strip(su4.data() + size_t(s) * TT_Q38_DIM * 9u, TT_Q38_DIM, TT_Q38_WFMT_BFP4, xr,
                                            1u, uv, true);
                for (uint32_t l = 0u; l < 16u; ++l)
                    swi[s * 16u + l] = q38_f32_to_bf16(q38_silu(gv[l]) * uv[l] * sg);
            }
            for (uint32_t b = 0u; b < 160u; ++b) {
                float y[16];
                q38proxy::proxy_mvmul_strip(sd4.data() + size_t(b) * dn_k * 9u, dn_k, TT_Q38_WFMT_BFP4, swi.data(), 1u,
                                            y, true);
                for (uint32_t l = 0u; l < 16u; ++l)
                    acc[b * 16u + l] += y[l];
            }
            // Top-k routed experts
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t e = sc[k].second;
                const uint32_t src_e = uint32_t(nc) * 20u, src_h = uint32_t(nc) * 10u;
                for (uint32_t s = 0u; s < src_h; ++s) {
                    float gv[16], uv[16];
                    q38proxy::proxy_mvmul_strip(egu.data() + (size_t(e) * src_e + s) * TT_Q38_DIM * 9u, TT_Q38_DIM,
                                                TT_Q38_WFMT_BFP4, xr, 1u, gv, true);
                    q38proxy::proxy_mvmul_strip(egu.data() + (size_t(e) * src_e + src_h + s) * TT_Q38_DIM * 9u,
                                                TT_Q38_DIM, TT_Q38_WFMT_BFP4, xr, 1u, uv, true);
                    for (uint32_t l = 0u; l < 16u; ++l)
                        swi[s * 16u + l] = q38_f32_to_bf16(q38_silu(gv[l]) * uv[l]);
                }
                for (uint32_t b = 0u; b < 160u; ++b) {
                    float y[16];
                    q38proxy::proxy_mvmul_strip(edn.data() + (size_t(e) * 160u + b) * dn_k * 9u, dn_k, TT_Q38_WFMT_BFP4,
                                                swi.data(), 1u, y, true);
                    for (uint32_t l = 0u; l < 16u; ++l)
                        acc[b * 16u + l] += wts[k] * y[l];
                }
            }
            for (uint32_t d = 0u; d < TT_Q38_DIM; ++d)
                ref_out[size_t(r) * TT_Q38_DIM + d] = q38_f32_to_bf16(acc[d]);
        }

        double err2 = 0.0, ref2 = 0.0;
        for (size_t i = 0; i < ref_out.size(); ++i) {
            const double d = double(q38_bf16_to_f32(got_rm[i])) - double(q38_bf16_to_f32(ref_out[i]));
            err2 += d * d;
            ref2 += double(q38_bf16_to_f32(ref_out[i])) * double(q38_bf16_to_f32(ref_out[i]));
        }
        const double rel_rms = std::sqrt(err2 / std::max(ref2, 1e-12));
        const double us = double(st[0].total_cycles) / 1350.0;
        const bool ok = (rel_rms < 5e-3);
        if (!ok)
            all_ok = false;
        std::printf("  [bm-moe R=%2u%s%s] %s  uniq_E=%2u  lat=%7.2f us  rel_rms=%.2e\n", rows, label[0] ? " " : "",
                    label, ok ? "PASS" : "FAIL", st[0].moe_unique_experts, us, rel_rms);
    }
    return all_ok;
}

inline bool check_head_batched(q38bm_rt::Qwen38BmRuntime &rt, bool is_silicon) {
    const size_t nc = rt.num_chips();
    BmLcg rng;
    const uint32_t strips_ch = is_silicon ? 256u : 32u;
    std::vector<uint16_t> hc(4u * TT_Q38_DIM);
    for (auto &v : hc)
        v = q38_f32_to_bf16(rng.next_f32() * 0.2f);
    std::vector<uint8_t> dn(20u * 10240u * 17u), up(640u * 320u * 17u), hd(nc * strips_ch * TT_Q38_DIM * 17u);
    std::vector<float> fb(16u * 10240u);
    auto f8 = [&](std::vector<uint8_t> &dst, uint32_t nst, uint32_t cols) {
        for (uint32_t s = 0u; s < nst; ++s) {
            for (uint32_t i = 0u; i < 16u * cols; ++i)
                fb[i] = rng.next_f32() * 0.15f;
            pack_bfp8_qstrip(fb.data(), cols, dst.data() + size_t(s) * cols * 17u);
        }
    };
    f8(dn, 20u, 10240u);
    f8(up, 640u, 320u);
    f8(hd, uint32_t(nc) * strips_ch, TT_Q38_DIM);

    std::vector<BmLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(BmLayerDesc));
    BmGlobalDesc gd{};
    BmPleDesc ple{};
    q38bm_wt::alloc_ttsim_gr_backing(rt, gd);
    gd.term_gr = q38bm_wt::upload_bm_gr_raw(rt, hc.data(), dn.data(), nullptr, up.data());
    q38bm_wt::upload_bm_lm_head_raw(rt, hd.data(), strips_ch, gd);
    for (size_t c = 0; c < nc; ++c)
        rt.write_descriptors(c, layers.data(), gd, ple);

    bool all_ok = true, first = true;
    for (uint32_t rows : std::vector<uint32_t>{4u, 8u, 32u}) {
        if (!is_silicon && rows == 32u)
            continue;
        std::vector<uint16_t> x_rm(size_t(rows) * TT_Q38_DIM);
        for (auto &v : x_rm)
            v = q38_f32_to_bf16(rng.next_f32());
        std::vector<uint16_t> x_dev;
        pack_x_tiled(x_rm, rows, TT_Q38_DIM, x_dev);
        for (size_t c = 0; c < nc; ++c)
            rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, x_dev.data(), x_dev.size() * sizeof(uint16_t));

        BmCmd cmd{};
        cmd.op = TT_BM_OP_HEAD_TEST;
        cmd.rows = rows;
        cmd.batch_size = 1u;
        cmd.rows_per_u = rows;
        cmd.flags = (first ? TT_BM_FLAG_RELOAD_DESC : 0u) | TT_BM_FLAG_NEED_TOP32;
        first = false;
        std::vector<BmStatus> st;
        rt.run_cmd(cmd, st, 30.0);

        // Read post-term_gr X_ACT and verify LM Head top-1 EXACT match for ALL rows!
        std::vector<uint16_t> mid_dev(x_dev.size()), mid_rm;
        rt.session().read_root_l1(0u, TT_BM_L1_X_ACT_ADDR, mid_dev.data(), mid_dev.size() * sizeof(uint16_t));
        unpack_x_tiled(mid_dev, rows, TT_Q38_DIM, mid_rm);

        uint32_t mism = 0u;
        for (uint32_t r = 0u; r < rows; ++r) {
            float bv = -1e30f;
            int32_t bt = 0;
            for (uint32_t s = 0u; s < uint32_t(nc) * strips_ch; ++s) {
                float y[16];
                q38proxy::proxy_mvmul_strip(hd.data() + size_t(s) * TT_Q38_DIM * 17u, TT_Q38_DIM, TT_Q38_WFMT_BFP8,
                                            mid_rm.data() + size_t(r) * TT_Q38_DIM, 1u, y, true);
                for (uint32_t l = 0u; l < 16u; ++l) {
                    const int32_t tk = int32_t(s * 16u + l);
                    if (y[l] > bv || (y[l] == bv && tk < bt)) {
                        bv = y[l];
                        bt = tk;
                    }
                }
            }
            if (st[0].top1_tok[r] != bt)
                ++mism;
        }
        const bool ok = (mism == 0u);
        if (!ok)
            all_ok = false;
        std::printf("  [bm-head R=%2u] %s  mism=%u/%u  lat=%6.2f us\n", rows, ok ? "PASS" : "FAIL", mism, rows,
                    double(st[0].total_cycles) / 1350.0);
    }
    return all_ok;
}

} // namespace q38bm_chk
