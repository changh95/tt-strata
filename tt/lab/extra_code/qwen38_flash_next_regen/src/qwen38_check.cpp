// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Bit-exact P1/P2 component and composed stack checks for `brisc_qwen38.cpp` on ttsim & QB2 silicon.
#include "qwen38_dev.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "qwen38_check_ops.h"
#include "qwen38_fw.h"
#include "qwen38_math.h"
#include "qwen38_proxy.h"
#include "qwen38_runtime.h"

namespace {

constexpr uint8_t brisc_qwen38_program[] = {
#include "brisc_qwen38.inc"
};
static_assert(sizeof(brisc_qwen38_program) <= TT_Q38_L1_CODE_END_ADDR, "brisc_qwen38 overflows L1 code budget");

using namespace q38chk;
using namespace q38proxy;
using namespace q38rt;

bool want_check(const char *only, const char *name) {
    return !only || std::strcmp(only, name) == 0;
}

// 1. Matvec checks: BFP4-LoFi (K=2560 & K=160 tail!), BFP8-HiFi2 (K=2560 & K=160 tail!), BF16-HiFi2 (K=2560).
bool check_matvec(Qwen38Runtime &rt) {
    SplitRng rng(1001ull);
    struct Case {
        const char *name;
        uint32_t cols;
        uint32_t strips;
        uint32_t wfmt;
        uint32_t rows;
    };
    const Case cases[] = {
        {"matvec-bfp4-2560-r1", 2560u, 16u, TT_Q38_WFMT_BFP4, 1u},
        {"matvec-bfp4-160-tail-r4", 160u, 16u, TT_Q38_WFMT_BFP4, 4u},
        {"matvec-bfp8-2560-r2", 2560u, 16u, TT_Q38_WFMT_BFP8, 2u},
        {"matvec-bfp8-160-tail-r1", 160u, 16u, TT_Q38_WFMT_BFP8, 1u},
        {"matvec-bf16-2560-r2", 2560u, 16u, TT_Q38_WFMT_BF16, 2u},
    };
    const size_t nc = rt.num_chips();
    bool ok = true;
    for (const Case &tc : cases) {
        const auto x = make_synth_bf16(rng, size_t(tc.rows) * tc.cols, 0.5f);
        std::vector<uint16_t> x_tiled;
        pack_tiled_bf16(x.data(), tc.rows, tc.cols, x_tiled);

        std::vector<std::vector<uint8_t>> strips(nc);
        std::vector<const uint8_t *> ptrs(nc);
        for (size_t c = 0; c < nc; ++c) {
            strips[c] = make_synth_strips(rng, tc.strips, tc.cols, tc.wfmt, 0.35f);
            ptrs[c] = strips[c].data();
        }
        const Qwen38MatDesc md = rt.upload_mat_strips(tc.cols, tc.strips, tc.wfmt, ptrs);
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_l1(c, rt.coord_noc(c), TT_Q38_L1_X_ACT_ADDR, x_tiled.data(),
                                  x_tiled.size() * sizeof(uint16_t));
        }
        Qwen38Cmd cmd{};
        cmd.op = TT_Q38_OP_MATVEC_TEST;
        cmd.rows = tc.rows;
        cmd.test_cols = tc.cols;
        cmd.test_strips = tc.strips;
        cmd.test_wfmt = tc.wfmt;
        cmd.test_dram_addr = md.dram_addr;
        cmd.test_strip_bytes = md.strip_bytes;
        cmd.test_max_strips_per_w = md.max_strips_per_w;
        std::vector<Qwen38Status> st;
        rt.run_cmd(cmd, st);

        for (size_t c = 0; c < nc; ++c) {
            std::vector<float> raw(size_t(tc.strips) * (tc.rows == 1u ? 16u : 128u));
            rt.session().read_l1(c, rt.coord_noc(c), TT_Q38_SCRATCH_Y_AUX, raw.data(), raw.size() * sizeof(float));
            std::vector<float> got, exp;
            unpack_tiled_f32(raw.data(), tc.rows, tc.strips * 16u, got);
            proxy_matmul(strips[c].data(), tc.strips, tc.cols, tc.wfmt, x.data(), tc.rows, exp);
            const std::string lbl = std::string(tc.name) + ":chip" + std::to_string(c);
            if (!check_f32_exact(lbl.c_str(), got.data(), exp.data(), got.size())) {
                ok = false;
            }
        }
    }
    return ok;
}

// 2. GR (Gated Residual read + write, stream-sharded across 1 or 4 chips!).
bool check_gr(Qwen38Runtime &rt, std::vector<Qwen38LayerDesc> &layers, Qwen38GlobalDesc &gd, Qwen38PleDesc &ple) {
    SplitRng rng(2002ull);
    const size_t nc = rt.num_chips();
    const uint32_t rows = 2u;

    std::vector<std::vector<uint16_t>> res(nc), hc_norm(nc), inj_w(nc);
    std::vector<std::vector<uint8_t>> down_s(nc), up_s(nc);
    std::vector<const uint8_t *> down_p(nc), up_p(nc);
    const uint32_t norm_addr = rt.alloc_dram_ch0(TT_Q38_DIM * 2u);
    const uint32_t inj_addr = rt.alloc_dram_ch0(4u * TT_Q38_DIM * 2u);
    for (size_t c = 0; c < nc; ++c) {
        res[c] = make_synth_bf16(rng, rows * TT_Q38_DIM, 0.7f);
        hc_norm[c] = make_synth_bf16(rng, TT_Q38_DIM, 0.2f);
        inj_w[c] = make_synth_bf16(rng, 4u * TT_Q38_DIM, 0.05f);
        down_s[c] = make_synth_strips(rng, 20u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, 0.08f);
        up_s[c] = make_synth_strips(rng, 160u, TT_Q38_GR_RANK, TT_Q38_WFMT_BFP8, 0.08f);
        down_p[c] = down_s[c].data();
        up_p[c] = up_s[c].data();
        rt.session().write_dram(c, 0u, norm_addr, hc_norm[c].data(), hc_norm[c].size() * 2u);
        rt.session().write_dram(c, 0u, inj_addr, inj_w[c].data(), inj_w[c].size() * 2u);
        std::vector<uint16_t> tiled;
        pack_tiled_bf16(res[c].data(), rows, TT_Q38_DIM, tiled);
        rt.session().write_l1(c, rt.coord_noc(c), TT_Q38_L1_H_RES_ADDR, tiled.data(), tiled.size() * 2u);
    }

    layers[0].attn_gr.hc_norm_addr = norm_addr;
    layers[0].attn_gr.inject_w_addr = inj_addr;
    layers[0].attn_gr.down_proj = rt.upload_mat_strips(TT_Q38_DIM, 20u, TT_Q38_WFMT_BFP8, down_p);
    layers[0].attn_gr.up_proj = rt.upload_mat_strips(TT_Q38_GR_RANK, 160u, TT_Q38_WFMT_BFP8, up_p);
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
    }

    Qwen38Cmd cmd{};
    cmd.op = TT_Q38_OP_GR_TEST;
    cmd.rows = rows;
    cmd.layer_start = 0u;
    cmd.flags = TT_Q38_FLAG_RELOAD_DESC;
    std::vector<Qwen38Status> st;
    rt.run_cmd(cmd, st);

    std::vector<uint16_t> exp_x;
    std::vector<std::vector<float>> inj_out;
    proxy_gr_read(res, hc_norm, inj_w, down_s, up_s, rows, rt.num_workers(), exp_x, inj_out);
    proxy_gr_write(exp_x, inj_out, rows, res);

    bool ok = true;
    for (size_t c = 0; c < nc; ++c) {
        std::vector<uint16_t> raw_x(160u * 128u), raw_r(160u * 128u), got_x, got_r;
        rt.session().read_l1(c, rt.coord_noc(c), TT_Q38_L1_X_ACT_ADDR, raw_x.data(), raw_x.size() * 2u);
        rt.session().read_l1(c, rt.coord_noc(c), TT_Q38_L1_H_RES_ADDR, raw_r.data(), raw_r.size() * 2u);
        unpack_tiled_bf16(raw_x.data(), rows, TT_Q38_DIM, got_x);
        unpack_tiled_bf16(raw_r.data(), rows, TT_Q38_DIM, got_r);
        if (!check_bf16_exact(("gr-read:chip" + std::to_string(c)).c_str(), got_x.data(), exp_x.data(), exp_x.size())) {
            ok = false;
        }
        if (!check_bf16_exact(("gr-write:chip" + std::to_string(c)).c_str(), got_r.data(), res[c].data(),
                              res[c].size())) {
            ok = false;
        }
    }
    return ok;
}

// 3. GDN Linear Attention (FP32 expm1 decay + 96-slice FP32 recurrence + plain RMSNorm * sigmoid(z) + out_proj AR).
bool check_gdn(Qwen38Runtime &rt, std::vector<Qwen38LayerDesc> &layers, Qwen38GlobalDesc &gd, Qwen38PleDesc &ple) {
    SplitRng rng(3003ull);
    const size_t nc = rt.num_chips();
    const uint32_t nw = rt.num_workers();
    const uint32_t sub_cnt = nw / TT_Q38_DRAM_CHANNELS;
    const uint32_t rows = 2u;

    const auto x_in = make_synth_bf16(rng, rows * TT_Q38_DIM, 0.5f);
    std::vector<uint16_t> x_tiled;
    pack_tiled_bf16(x_in.data(), rows, TT_Q38_DIM, x_tiled);

    std::vector<std::vector<uint8_t>> m0s(nc), m1s(nc), m2s(nc), m3s(nc);
    std::vector<const uint8_t *> m0p(nc), m1p(nc), m2p(nc), m3p(nc);
    std::vector<std::vector<uint16_t>> conv_w(nc), norm_w(nc);
    std::vector<std::vector<float>> a_log(nc), dt_bias(nc), conv_hist(nc), state(nc);

    const uint32_t max_qkv_s = (160u + nw - 1u) / nw;
    const uint32_t cw_addr = rt.alloc_dram_all_ch(sub_cnt * max_qkv_s * 128u);
    const uint32_t ch_addr = rt.alloc_dram_all_ch(sub_cnt * max_qkv_s * 192u);
    const uint32_t st_addr = rt.alloc_dram_all_ch(TT_Q38_GDN_V_HEADS * 8192u);
    const uint32_t p0_addr = rt.alloc_dram_ch0(384u);

    for (size_t c = 0; c < nc; ++c) {
        m0s[c] = make_synth_strips(rng, 160u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, 0.06f);
        m1s[c] = make_synth_strips(rng, 96u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, 0.06f);
        m2s[c] = make_synth_strips(rng, 2u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, 0.06f);
        m3s[c] = make_synth_strips(rng, 160u, TT_Q38_GDN_V_DIM, TT_Q38_WFMT_BFP8, 0.06f);
        m0p[c] = m0s[c].data();
        m1p[c] = m1s[c].data();
        m2p[c] = m2s[c].data();
        m3p[c] = m3s[c].data();

        conv_w[c] = make_synth_bf16(rng, TT_Q38_GDN_QKV_DIM * 4u, 0.3f);
        conv_hist[c].resize(TT_Q38_GDN_QKV_DIM * 3u);
        for (float &v : conv_hist[c]) {
            v = rng.next_f32(0.25f);
        }
        // Include near-zero decay regime (-0.0004) to exercise FP32 expm1!
        a_log[c].resize(TT_Q38_GDN_V_HEADS);
        dt_bias[c].resize(TT_Q38_GDN_V_HEADS);
        for (uint32_t vh = 0u; vh < TT_Q38_GDN_V_HEADS; ++vh) {
            a_log[c][vh] = (vh & 1u) ? -7.5f : rng.next_f32(0.5f);
            dt_bias[c][vh] = (vh & 1u) ? -1.0f : rng.next_f32(0.3f);
        }
        norm_w[c] = make_synth_bf16(rng, TT_Q38_GDN_HEAD_DIM, 0.8f);
        state[c].resize(TT_Q38_GDN_V_HEADS * TT_Q38_GDN_HEAD_DIM * TT_Q38_GDN_HEAD_DIM);
        for (float &v : state[c]) {
            v = rng.next_f32(0.15f);
        }

        // Upload param0 to DRAM ch 0.
        uint8_t p0[352]{};
        std::memcpy(p0, a_log[c].data(), 48u);
        std::memcpy(p0 + 48u, dt_bias[c].data(), 48u);
        std::memcpy(p0 + 96u, norm_w[c].data(), 256u);
        rt.session().write_dram(c, 0u, p0_addr, p0, sizeof(p0));

        // Upload striped conv_w, conv_hist, and 96-slice FP32 GDN state across 8 DRAM chs.
        std::vector<uint8_t> cw_ch(sub_cnt * max_qkv_s * 128u, 0u);
        std::vector<uint8_t> ch_ch(sub_cnt * max_qkv_s * 192u, 0u);
        std::vector<float> st_ch(TT_Q38_GDN_V_HEADS * 2048u, 0.0f);
        for (uint32_t ch = 0u; ch < TT_Q38_DRAM_CHANNELS; ++ch) {
            std::fill(cw_ch.begin(), cw_ch.end(), 0u);
            std::fill(ch_ch.begin(), ch_ch.end(), 0u);
            for (uint32_t sub = 0u; sub < sub_cnt; ++sub) {
                const uint32_t w = ch * sub_cnt + sub;
                uint32_t s0 = 0u;
                uint32_t s1 = 0u;
                q38_strip_range(160u, w, nw, s0, s1);
                if (s1 > s0) {
                    std::memcpy(cw_ch.data() + sub * max_qkv_s * 128u, conv_w[c].data() + s0 * 16u * 4u,
                                (s1 - s0) * 128u);
                    std::memcpy(ch_ch.data() + sub * max_qkv_s * 192u, conv_hist[c].data() + s0 * 16u * 3u,
                                (s1 - s0) * 192u);
                }
            }
            for (uint32_t vh = 0u; vh < TT_Q38_GDN_V_HEADS; ++vh) {
                for (uint32_t row = 0u; row < TT_Q38_GDN_HEAD_DIM; ++row) {
                    for (uint32_t col = 0u; col < 16u; ++col) {
                        st_ch[vh * 2048u + row * 16u + col] = state[c][(vh * 128u + row) * 128u + ch * 16u + col];
                    }
                }
            }
            rt.session().write_dram(c, ch, cw_addr, cw_ch.data(), cw_ch.size());
            rt.session().write_dram(c, ch, ch_addr, ch_ch.data(), ch_ch.size());
            rt.session().write_dram(c, ch, st_addr, st_ch.data(), st_ch.size() * sizeof(float));
        }
        rt.session().write_l1(c, rt.coord_noc(c), TT_Q38_L1_X_ACT_ADDR, x_tiled.data(), x_tiled.size() * 2u);
    }

    layers[0].is_qsa = 0u;
    layers[0].m0 = rt.upload_mat_strips(TT_Q38_DIM, 160u, TT_Q38_WFMT_BFP8, m0p);
    layers[0].m1 = rt.upload_mat_strips(TT_Q38_DIM, 96u, TT_Q38_WFMT_BFP8, m1p);
    layers[0].m2 = rt.upload_mat_strips(TT_Q38_DIM, 2u, TT_Q38_WFMT_BFP8, m2p);
    layers[0].m3 = rt.upload_mat_strips(TT_Q38_GDN_V_DIM, 160u, TT_Q38_WFMT_BFP8, m3p);
    layers[0].param0_addr = p0_addr;
    layers[0].state_addr = st_addr;
    layers[0].aux_state_addr = ch_addr;
    layers[0].gdn_conv_w_addr = cw_addr;
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
    }

    Qwen38Cmd cmd{};
    cmd.op = TT_Q38_OP_GDN_TEST;
    cmd.rows = rows;
    cmd.layer_start = 0u;
    cmd.flags = TT_Q38_FLAG_RELOAD_DESC;
    std::vector<Qwen38Status> st;
    rt.run_cmd(cmd, st);

    // Host bit-exact proxy of `run_gdn_core`.
    std::vector<std::vector<float>> out_parts(nc);
    for (size_t c = 0; c < nc; ++c) {
        std::vector<float> qkv_f, z_f, ab_f;
        proxy_matmul(m0s[c].data(), 160u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, x_in.data(), rows, qkv_f);
        proxy_matmul(m1s[c].data(), 96u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, x_in.data(), rows, z_f);
        proxy_matmul(m2s[c].data(), 2u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, x_in.data(), rows, ab_f);

        std::vector<uint16_t> qkv_b(qkv_f.size()), z_b(z_f.size());
        for (size_t i = 0; i < qkv_f.size(); ++i) {
            qkv_b[i] = pack_f32_to_bf16_bh(qkv_f[i]);
        }
        for (size_t i = 0; i < z_f.size(); ++i) {
            z_b[i] = pack_f32_to_bf16_bh(z_f[i]);
        }
        for (uint32_t ch = 0u; ch < TT_Q38_GDN_QKV_DIM; ++ch) {
            const float w0 = q38_bf16_to_f32(conv_w[c][ch * 4u + 0u]);
            const float w1 = q38_bf16_to_f32(conv_w[c][ch * 4u + 1u]);
            const float w2 = q38_bf16_to_f32(conv_w[c][ch * 4u + 2u]);
            const float w3 = q38_bf16_to_f32(conv_w[c][ch * 4u + 3u]);
            float s0 = conv_hist[c][ch * 3u + 0u];
            float s1 = conv_hist[c][ch * 3u + 1u];
            float s2 = conv_hist[c][ch * 3u + 2u];
            for (uint32_t r = 0u; r < rows; ++r) {
                uint16_t &cell = qkv_b[r * TT_Q38_GDN_QKV_DIM + ch];
                const float s3 = q38_bf16_to_f32(cell);
                cell = q38_f32_to_bf16(q38_silu(s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3));
                s0 = s1;
                s1 = s2;
                s2 = s3;
            }
        }
        std::vector<uint16_t> gdn_bf16(rows * TT_Q38_GDN_V_DIM, 0u);
        for (uint32_t r = 0u; r < rows; ++r) {
            float qn[4][128], kn[4][128];
            for (uint32_t qkh = 0u; qkh < 4u; ++qkh) {
                float qsq = 0.0f, ksq = 0.0f;
                for (uint32_t d = 0u; d < 128u; ++d) {
                    qn[qkh][d] = q38_bf16_to_f32(qkv_b[r * TT_Q38_GDN_QKV_DIM + qkh * 128u + d]);
                    kn[qkh][d] = q38_bf16_to_f32(qkv_b[r * TT_Q38_GDN_QKV_DIM + 512u + qkh * 128u + d]);
                    qsq += qn[qkh][d] * qn[qkh][d];
                    ksq += kn[qkh][d] * kn[qkh][d];
                }
                const float iq = q38_rsqrtf(qsq + 1e-6f) * 0.08838834764831845f;
                const float ik = q38_rsqrtf(ksq + 1e-6f);
                for (uint32_t d = 0u; d < 128u; ++d) {
                    qn[qkh][d] = qn[qkh][d] * iq;
                    kn[qkh][d] = kn[qkh][d] * ik;
                }
            }
            for (uint32_t vh = 0u; vh < 12u; ++vh) {
                const uint32_t qkh = vh / 3u;
                const float am1 =
                    q38_expm1f(-q38_expf(a_log[c][vh]) * q38_softplus(ab_f[r * 32u + vh] + dt_bias[c][vh]));
                const float beta = q38_sigmoid(ab_f[r * 32u + 16u + vh]);
                float out_h[128];
                for (uint32_t col = 0u; col < 128u; ++col) {
                    float pred = 0.0f;
                    for (uint32_t row = 0u; row < 128u; ++row) {
                        float &s = state[c][(vh * 128u + row) * 128u + col];
                        s = __builtin_fmaf(am1, s, s);
                        pred = __builtin_fmaf(kn[qkh][row], s, pred);
                    }
                    const float vval = q38_bf16_to_f32(qkv_b[r * TT_Q38_GDN_QKV_DIM + 1024u + vh * 128u + col]);
                    const float delta = (vval - pred) * beta;
                    float res = 0.0f;
                    for (uint32_t row = 0u; row < 128u; ++row) {
                        float &s = state[c][(vh * 128u + row) * 128u + col];
                        s = __builtin_fmaf(kn[qkh][row], delta, s);
                        res = __builtin_fmaf(qn[qkh][row], s, res);
                    }
                    out_h[col] = res;
                }
                float sq = 0.0f;
                for (uint32_t cb_i = 0u; cb_i < 8u; ++cb_i) {
                    float sl_sq = 0.0f;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        const float v = out_h[cb_i * 16u + l];
                        sl_sq += v * v;
                    }
                    sq += sl_sq;
                }
                const float ir = q38_rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);
                for (uint32_t d = 0u; d < 128u; ++d) {
                    const float normed = out_h[d] * ir * q38_bf16_to_f32(norm_w[c][d]);
                    const float zv = q38_bf16_to_f32(z_b[r * TT_Q38_GDN_V_DIM + vh * 128u + d]);
                    gdn_bf16[r * TT_Q38_GDN_V_DIM + vh * 128u + d] = q38_f32_to_bf16(normed * q38_sigmoid(zv));
                }
            }
        }
        proxy_matmul(m3s[c].data(), 160u, TT_Q38_GDN_V_DIM, TT_Q38_WFMT_BFP8, gdn_bf16.data(), rows, out_parts[c]);
    }
    std::vector<uint16_t> exp_out(rows * TT_Q38_DIM, 0u);
    for (size_t i = 0; i < exp_out.size(); ++i) {
        float acc = 0.0f;
        for (size_t c = 0; c < nc; ++c) {
            acc += out_parts[c][i];
        }
        exp_out[i] = pack_f32_to_bf16_bh(acc);
    }

    bool ok = true;
    for (size_t c = 0; c < nc; ++c) {
        std::vector<uint16_t> raw(160u * 128u), got;
        rt.session().read_l1(c, rt.coord_noc(c), TT_Q38_L1_X_ACT_ADDR, raw.data(), raw.size() * 2u);
        unpack_tiled_bf16(raw.data(), rows, TT_Q38_DIM, got);
        if (!check_bf16_exact(("gdn:chip" + std::to_string(c)).c_str(), got.data(), exp_out.data(), exp_out.size())) {
            ok = false;
        }
    }
    return ok;
}

bool check_wrap(Qwen38Runtime &rt) {
    const uint32_t seeds[2] = {0x7FFFFFFCu, 0xFFFFFFFCu};
    bool ok = true;
    for (uint32_t seed : seeds) {
        Qwen38Cmd cmd{};
        cmd.op = TT_Q38_OP_WRAP_TEST;
        cmd.pos = seed;
        cmd.rows = 8u;
        std::vector<Qwen38Status> st;
        rt.run_cmd(cmd, st, 10.0);
        const uint32_t exp_phase = seed + 16u;
        uint32_t exp_sum = 0u;
        for (size_t c = 0; c < rt.num_chips(); ++c) {
            exp_sum += seed + 7u + uint32_t(c) * 100u;
        }
        for (size_t c = 0; c < rt.num_chips(); ++c) {
            const uint32_t got_phase = uint32_t(st[c].top1_tok[0]);
            const uint32_t got_sum = uint32_t(st[c].top1_tok[1]);
            if (got_phase != exp_phase || got_sum != exp_sum) {
                std::fprintf(stderr, "FAIL [wrap 0x%08x chip%zu]: phase=0x%08x(exp 0x%08x) sum=0x%08x(exp 0x%08x)\n",
                             seed, c, got_phase, exp_phase, got_sum, exp_sum);
                ok = false;
            }
        }
        if (ok) {
            std::printf("PASS [wrap 0x%08x -> 0x%08x]: 8x (ring_AG + mcast + release) across boundary OK\n", seed,
                        exp_phase);
        }
    }
    return ok;
}

} // namespace

// Remaining checks (qsa4096, moe, ple, head, mtp, stack2, stack48) live in `src/qwen38_check_p2.cpp`.
bool run_qwen38_check_p2(Qwen38Runtime &rt, std::vector<Qwen38LayerDesc> &layers, Qwen38GlobalDesc &gd,
                         Qwen38PleDesc &ple, const char *only);

bool run_qwen38_check(TtFirmwareBackend backend, const char *sim_path, size_t chips, const char *only) {
    Qwen38Runtime rt;
    rt.open(backend, sim_path, chips, brisc_qwen38_program, sizeof(brisc_qwen38_program));
    std::vector<Qwen38LayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    Qwen38GlobalDesc gd{};
    Qwen38PleDesc ple{};
    std::memset(layers.data(), 0, layers.size() * sizeof(Qwen38LayerDesc));

    // Upload RoPE table for pos 0..4111 (covers pos=4098 QSA sparse gate!).
    const auto rope = make_rope_table(4112u);
    gd.rope_addr = rt.alloc_dram_ch0(uint32_t(rope.size() * sizeof(float)));
    gd.max_seq_len = 4112u;
    gd.max_batch = 1u;
    for (size_t c = 0; c < rt.num_chips(); ++c) {
        rt.session().write_dram(c, 0u, gd.rope_addr, rope.data(), rope.size() * sizeof(float));
        rt.write_descriptors(c, layers.data(), gd, ple);
    }

    bool ok = true;
    if (want_check(only, "matvec")) {
        ok &= check_matvec(rt);
    }
    if (want_check(only, "gr")) {
        ok &= check_gr(rt, layers, gd, ple);
    }
    if (want_check(only, "gdn")) {
        ok &= check_gdn(rt, layers, gd, ple);
    }
    if (want_check(only, "wrap")) {
        ok &= check_wrap(rt);
    }
    ok &= run_qwen38_check_p2(rt, layers, gd, ple, only);
    return ok;
}
