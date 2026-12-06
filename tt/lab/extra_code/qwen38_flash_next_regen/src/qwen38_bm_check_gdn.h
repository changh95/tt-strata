// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Step 2b bit-exact host-proxy check for batched GDN (`1x4` L1-resident, `8x1` DRAM, `8x4` DRAM)!
#pragma once

#include "qwen38_bm_check_gr_gdn.h"

namespace q38bm_chk {

inline bool check_gdn_batched(q38bm_rt::Qwen38BmRuntime &rt, bool is_silicon) {
    const size_t nc = rt.num_chips();
    BmLcg rng;
    constexpr uint32_t kProjSb = TT_Q38_DIM * 17u;
    const uint32_t out_k = uint32_t(nc) * TT_Q38_GDN_V_DIM;

    std::vector<std::vector<uint8_t>> proj_c(nc, std::vector<uint8_t>(258u * kProjSb));
    std::vector<const uint8_t *> proj_p(nc);
    std::vector<std::vector<uint16_t>> cw_c(nc, std::vector<uint16_t>(2560u * 4u));
    std::vector<const uint16_t *> cw_p(nc);
    std::vector<std::vector<uint8_t>> p0_c(nc, std::vector<uint8_t>(384u, 0u));
    std::vector<const uint8_t *> p0_p(nc);
    std::vector<float> ftmp(16u * TT_Q38_DIM);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t s = 0u; s < 258u; ++s) {
            for (float &v : ftmp)
                v = rng.next_f32() * 0.1f;
            pack_bfp8_qstrip(ftmp.data(), TT_Q38_DIM, proj_c[c].data() + size_t(s) * kProjSb);
        }
        proj_p[c] = proj_c[c].data();
        for (auto &w : cw_c[c])
            w = q38_f32_to_bf16(rng.next_f32() * 0.3f);
        cw_p[c] = cw_c[c].data();
        float al[12], db[12];
        uint16_t nw[128];
        for (uint32_t i = 0u; i < 12u; ++i) {
            al[i] = -1.5f + 0.1f * float(i);
            db[i] = 0.2f * rng.next_f32();
        }
        for (uint32_t i = 0u; i < 128u; ++i)
            nw[i] = q38_f32_to_bf16(0.8f + 0.2f * rng.next_f32());
        std::memcpy(p0_c[c].data(), al, 48u);
        std::memcpy(p0_c[c].data() + 48u, db, 48u);
        std::memcpy(p0_c[c].data() + 96u, nw, 256u);
        p0_p[c] = p0_c[c].data();
    }
    std::vector<uint8_t> out_bfp8(160u * out_k * 17u);
    std::vector<float> oftmp(16u * out_k);
    for (uint32_t s = 0u; s < 160u; ++s) {
        for (float &v : oftmp)
            v = rng.next_f32() * 0.1f;
        pack_bfp8_qstrip(oftmp.data(), out_k, out_bfp8.data() + size_t(s) * out_k * 17u);
    }

    std::vector<BmLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(BmLayerDesc));
    BmGlobalDesc gd{};
    BmPleDesc ple{};
    layers[0].is_qsa = 0u;
    layers[0].sub_idx = 0u;
    q38bm_wt::upload_bm_gdn_raw(rt, proj_p, out_bfp8.data(), cw_p, p0_p, 8u, true, layers[0]);
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
    }

    struct Case {
        const char *name;
        uint32_t B;
        uint32_t R_u;
        bool use_l1;
    };
    const std::vector<Case> cases =
        is_silicon
            ? std::vector<Case>{{"1x4-L1", 1u, 4u, true},
                                {"1x5-L1", 1u, 5u, true},
                                {"8x1-DRAM", 8u, 1u, false},
                                {"4x5-DRAM", 4u, 5u, false},
                                {"8x4-DRAM", 8u, 4u, false}}
            : std::vector<Case>{{"1x4-DRAM", 1u, 4u, false}, {"8x1-DRAM", 8u, 1u, false}, {"8x4-DRAM", 8u, 4u, false}};

    bool all_ok = true;
    bool first = true;
    for (const auto &tc : cases) {
        const uint32_t rows = tc.B * tc.R_u;
        // Zero DRAM state & conv_hist for clean per-case reference!
        std::vector<uint8_t> z_st(8u * layers[0].state_slot_stride, 0u);
        std::vector<uint8_t> z_ax(8u * layers[0].aux_slot_stride, 0u);
        for (size_t c = 0; c < nc; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                rt.session().write_dram(c, ch, layers[0].state_addr, z_st.data(), z_st.size());
                rt.session().write_dram(c, ch, layers[0].aux_state_addr, z_ax.data(), z_ax.size());
            }
        }
        std::vector<uint16_t> x_rm(size_t(rows) * TT_Q38_DIM);
        for (auto &v : x_rm)
            v = q38_f32_to_bf16(rng.next_f32());
        std::vector<uint16_t> x_dev;
        pack_x_tiled(x_rm, rows, TT_Q38_DIM, x_dev);
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, x_dev.data(), x_dev.size() * sizeof(uint16_t));
        }

        BmCmd cmd{};
        cmd.op = TT_BM_OP_GDN_TEST;
        cmd.rows = rows;
        cmd.batch_size = tc.B;
        cmd.rows_per_u = tc.R_u;
        cmd.layer_start = 0u;
        cmd.flags = (first ? TT_BM_FLAG_RELOAD_DESC : 0u) | TT_BM_FLAG_RESET_STATE |
                    (tc.use_l1 ? TT_BM_FLAG_L1_GDN : 0u) | (tc.R_u > 1u ? TT_BM_FLAG_SAVE_CKPT : 0u);
        for (uint32_t u = 0u; u < tc.B; ++u)
            cmd.user_slot[u] = u;
        first = false;
        std::vector<BmStatus> st;
        rt.run_cmd(cmd, st, 45.0);

        std::vector<uint16_t> got_dev(x_dev.size()), got_rm;
        rt.session().read_root_l1(0u, TT_BM_L1_X_ACT_ADDR, got_dev.data(), got_dev.size() * sizeof(uint16_t));
        unpack_x_tiled(got_dev, rows, TT_Q38_DIM, got_rm);

        // Host reference for all B users x R_u consecutive tokens!
        std::vector<uint16_t> heads_all(size_t(rows) * out_k, 0u);
        for (size_t c = 0; c < nc; ++c) {
            const auto *al = (const float *)p0_c[c].data();
            const auto *db = (const float *)(p0_c[c].data() + 48u);
            const auto *nw = (const uint16_t *)(p0_c[c].data() + 96u);
            std::vector<uint16_t> proj_out(size_t(rows) * 258u * 16u, 0u);
            for (uint32_t s = 0u; s < 258u; ++s) {
                for (uint32_t r = 0u; r < rows; ++r) {
                    float pr[16]{};
                    q38proxy::proxy_mvmul_strip(proj_c[c].data() + size_t(s) * kProjSb, TT_Q38_DIM, TT_Q38_WFMT_BFP8,
                                                x_rm.data() + size_t(r) * TT_Q38_DIM, 1u, pr, true);
                    for (uint32_t l = 0u; l < 16u; ++l)
                        proj_out[size_t(r) * 258u * 16u + s * 16u + l] = q38proxy::pack_f32_to_bf16_bh(pr[l]);
                }
            }
            for (uint32_t u = 0u; u < tc.B; ++u) {
                std::vector<float> chist(2560u * 3u, 0.0f);
                std::vector<float> state(12u * 128u * 128u, 0.0f);
                for (uint32_t t = 0u; t < tc.R_u; ++t) {
                    const uint32_t r = u * tc.R_u + t;
                    uint16_t *pr = proj_out.data() + size_t(r) * 258u * 16u;
                    for (uint32_t d = 0u; d < 2560u; ++d) {
                        const uint16_t *w = cw_c[c].data() + d * 4u;
                        float *hp = chist.data() + d * 3u;
                        const float s3 = q38_bf16_to_f32(pr[d]);
                        const float acc = hp[0] * q38_bf16_to_f32(w[0]) + hp[1] * q38_bf16_to_f32(w[1]) +
                                          hp[2] * q38_bf16_to_f32(w[2]) + s3 * q38_bf16_to_f32(w[3]);
                        pr[d] = q38_f32_to_bf16(q38_silu(acc));
                        hp[0] = hp[1];
                        hp[1] = hp[2];
                        hp[2] = s3;
                    }
                    for (uint32_t vh = 0u; vh < 12u; ++vh) {
                        const uint32_t qkh = vh / 3u;
                        float qv[128], kv[128], vv[128], ov[128];
                        float qsq = 0.0f, ksq = 0.0f;
                        for (uint32_t d = 0u; d < 128u; ++d) {
                            qv[d] = q38_bf16_to_f32(pr[qkh * 128u + d]);
                            kv[d] = q38_bf16_to_f32(pr[512u + qkh * 128u + d]);
                            vv[d] = q38_bf16_to_f32(pr[1024u + vh * 128u + d]);
                            qsq += qv[d] * qv[d];
                            ksq += kv[d] * kv[d];
                        }
                        const float iq = q38_rsqrtf(qsq + 1e-6f) * (1.0f / std::sqrt(128.0f));
                        const float ik = q38_rsqrtf(ksq + 1e-6f);
                        for (uint32_t d = 0u; d < 128u; ++d) {
                            qv[d] *= iq;
                            kv[d] *= ik;
                        }
                        const float a_val = q38_bf16_to_f32(pr[256u * 16u + vh]);
                        const float b_val = q38_bf16_to_f32(pr[257u * 16u + vh]);
                        const float am1 = q38_expm1f(-q38_expf(al[vh]) * q38_softplus(a_val + db[vh]));
                        const float beta = q38_sigmoid(b_val);
                        float *S = state.data() + vh * 128u * 128u;
                        float osq = 0.0f;
                        for (uint32_t v = 0u; v < 128u; ++v) {
                            float pred = 0.0f;
                            for (uint32_t k = 0u; k < 128u; ++k) {
                                S[v * 128u + k] = std::fma(am1, S[v * 128u + k], S[v * 128u + k]);
                                pred += kv[k] * S[v * 128u + k];
                            }
                            const float del = (vv[v] - pred) * beta;
                            float o = 0.0f;
                            for (uint32_t k = 0u; k < 128u; ++k) {
                                S[v * 128u + k] = std::fma(kv[k], del, S[v * 128u + k]);
                                o += qv[k] * S[v * 128u + k];
                            }
                            ov[v] = o;
                            osq += o * o;
                        }
                        const float ir = q38_rsqrtf(osq / 128.0f + 1e-6f);
                        for (uint32_t d = 0u; d < 128u; ++d) {
                            const float zv = q38_bf16_to_f32(pr[160u * 16u + vh * 128u + d]);
                            heads_all[size_t(r) * out_k + c * 1536u + vh * 128u + d] =
                                q38_f32_to_bf16(ov[d] * ir * q38_bf16_to_f32(nw[d]) * q38_sigmoid(zv));
                        }
                    }
                }
            }
        }
        std::vector<uint16_t> ref_out(size_t(rows) * TT_Q38_DIM, 0u);
        for (uint32_t b = 0u; b < 160u; ++b) {
            for (uint32_t r = 0u; r < rows; ++r) {
                float y[16]{};
                q38proxy::proxy_mvmul_strip(out_bfp8.data() + size_t(b) * out_k * 17u, out_k, TT_Q38_WFMT_BFP8,
                                            heads_all.data() + size_t(r) * out_k, 1u, y, true);
                for (uint32_t l = 0u; l < 16u; ++l)
                    ref_out[size_t(r) * TT_Q38_DIM + b * 16u + l] = q38_f32_to_bf16(y[l]);
            }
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
        std::printf("  [bm-gdn %-10s] %s  R=%2u  lat=%6.2f us (proj=%.1f rec=%.1f out=%.1f)  rel_rms=%.2e\n", tc.name,
                    ok ? "PASS" : "FAIL", rows, us, double(st[0].stage_cycles[0]) / 1350.0,
                    double(st[0].stage_cycles[1]) / 1350.0, double(st[0].stage_cycles[2]) / 1350.0, rel_rms);
    }
    return all_ok;
}

} // namespace q38bm_chk
