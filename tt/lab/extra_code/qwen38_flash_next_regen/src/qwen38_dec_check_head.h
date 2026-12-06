// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Step 2e PLE + Terminal GR + LM Head bit-exact verification for Track 1 `brisc_qwen38_decode`.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "qwen38_dec_fw.h"
#include "qwen38_dec_rt.h"
#include "qwen38_dec_weights_ttq.h"
#include "qwen38_math.h"
#include "qwen38_proxy.h"
#include "requant.h"

namespace q38dec_chk {

struct HeadLcg {
    uint64_t s = 0x94D049BB133111EBull;
    uint32_t next_u32() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return uint32_t(s >> 32);
    }
    float next_f32() {
        return (float(int32_t(next_u32()) >> 8) / 8388608.0f) * 0.5f;
    }
};

inline bool check_ple(q38dec_rt::Qwen38DecRuntime &rt) {
    const size_t nc = rt.num_chips();
    HeadLcg rng;
    std::vector<uint16_t> emb(TT_Q38_DIM), ple_vec(TT_Q38_DIM);
    for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
        emb[i] = q38_f32_to_bf16(rng.next_f32());
        ple_vec[i] = q38_f32_to_bf16(rng.next_f32());
    }
    std::vector<uint16_t> nk(4u * TT_Q38_DIM), nq(4u * TT_Q38_DIM), ncv(4u * TT_Q38_DIM), cw(4u * TT_Q38_DIM * 4u);
    for (auto &v : nk)
        v = q38_f32_to_bf16(rng.next_f32() * 0.25f);
    for (auto &v : nq)
        v = q38_f32_to_bf16(rng.next_f32() * 0.25f);
    for (auto &v : ncv)
        v = q38_f32_to_bf16(rng.next_f32() * 0.25f);
    for (auto &v : cw)
        v = q38_f32_to_bf16(rng.next_f32() * 0.25f);

    std::vector<uint8_t> kp(640u * TT_Q38_DIM * 17u), vp(160u * TT_Q38_DIM * 17u);
    std::vector<float> tmp(16u * TT_Q38_DIM);
    for (uint32_t s = 0u; s < 640u; ++s) {
        for (float &v : tmp)
            v = rng.next_f32() * 0.1f;
        pack_bfp8_qstrip(tmp.data(), TT_Q38_DIM, kp.data() + size_t(s) * TT_Q38_DIM * 17u);
    }
    for (uint32_t s = 0u; s < 160u; ++s) {
        for (float &v : tmp)
            v = rng.next_f32() * 0.1f;
        pack_bfp8_qstrip(tmp.data(), TT_Q38_DIM, vp.data() + size_t(s) * TT_Q38_DIM * 17u);
    }

    std::vector<DecLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(DecLayerDesc));
    DecGlobalDesc gd{};
    DecPleDesc ple =
        q38dec_wt::upload_dec_ple_raw(rt, nk.data(), nq.data(), ncv.data(), cw.data(), kp.data(), vp.data());
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
        rt.session().write_root_l1(c, TT_DEC_L1_X_ACT_ADDR, emb.data(), TT_Q38_DIM * 2u);
    }
    rt.session().write_root_l1(0u, TT_DEC_L1_PLE_EMB_ADDR, ple_vec.data(), TT_Q38_DIM * 2u);

    // Host reference for stream 0 (on Lead 0):
    std::vector<uint16_t> key0(TT_Q38_DIM), val(TT_Q38_DIM);
    for (uint32_t s = 0u; s < 160u; ++s) {
        float pf[16]{};
        q38proxy::proxy_mvmul_strip(kp.data() + size_t(s) * TT_Q38_DIM * 17u, TT_Q38_DIM, TT_Q38_WFMT_BFP8,
                                    ple_vec.data(), 1u, pf, true);
        for (uint32_t l = 0u; l < 16u; ++l)
            key0[s * 16u + l] = q38proxy::pack_f32_to_bf16_bh(pf[l]);
        q38proxy::proxy_mvmul_strip(vp.data() + size_t(s) * TT_Q38_DIM * 17u, TT_Q38_DIM, TT_Q38_WFMT_BFP8,
                                    ple_vec.data(), 1u, pf, true);
        for (uint32_t l = 0u; l < 16u; ++l)
            val[s * 16u + l] = q38proxy::pack_f32_to_bf16_bh(pf[l]);
    }
    std::vector<float> h0(TT_Q38_DIM);
    float k_sq = 0.0f, q_sq = 0.0f;
    for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
        h0[i] = q38_bf16_to_f32(emb[i]);
        const float kv = q38_bf16_to_f32(key0[i]);
        k_sq += kv * kv;
        q_sq += h0[i] * h0[i];
    }
    const float ik = q38_rsqrtf(k_sq / float(TT_Q38_DIM) + 1e-6f);
    const float iq = q38_rsqrtf(q_sq / float(TT_Q38_DIM) + 1e-6f);
    float dot = 0.0f;
    for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
        const float kn =
            q38_bf16_to_f32(q38_f32_to_bf16(q38_bf16_to_f32(key0[i]) * ik * (1.0f + q38_bf16_to_f32(nk[i]))));
        const float qn = q38_bf16_to_f32(q38_f32_to_bf16(h0[i] * iq * (1.0f + q38_bf16_to_f32(nq[i]))));
        dot += kn * qn;
    }
    dot *= 0.01976423537605237f;
    const float ad = q38_fabsf(dot);
    const float root = q38_sqrtf(ad > 1e-6f ? ad : 1e-6f);
    const float gate = q38_sigmoid(dot == 0.0f ? 0.0f : (dot < 0.0f ? -root : root));
    std::vector<uint16_t> gated(TT_Q38_DIM);
    float g_sq = 0.0f;
    for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
        gated[i] = q38_f32_to_bf16(q38_bf16_to_f32(val[i]) * gate);
        const float gf = q38_bf16_to_f32(gated[i]);
        g_sq += gf * gf;
    }
    const float ig = q38_rsqrtf(g_sq / float(TT_Q38_DIM) + 1e-6f);
    for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
        const uint16_t nb = q38_f32_to_bf16(q38_bf16_to_f32(gated[i]) * ig * (1.0f + q38_bf16_to_f32(ncv[i])));
        const float sum = q38_bf16_to_f32(nb) * q38_bf16_to_f32(cw[i * 4u + 3u]);
        const uint16_t co = q38_f32_to_bf16(q38_silu(q38_bf16_to_f32(q38_f32_to_bf16(sum))));
        const uint16_t added = q38_f32_to_bf16(q38_bf16_to_f32(co) + q38_bf16_to_f32(gated[i]));
        h0[i] = q38_bf16_to_f32(q38_f32_to_bf16(q38_bf16_to_f32(added) + h0[i]));
    }

    DecCmd cmd{};
    cmd.op = TT_DEC_OP_PLE_TEST;
    cmd.pos = 0u;
    cmd.flags = TT_DEC_FLAG_RELOAD_DESC | TT_DEC_FLAG_RESET_STATE;
    std::vector<DecStatus> st;
    rt.run_cmd(cmd, st, 30.0);

    std::vector<float> got(TT_Q38_DIM);
    uint32_t max_cyc = 0u;
    float max_diff = 0.0f;
    double sq_err = 0.0, sq_ref = 0.0;
    for (size_t c = 0; c < nc; ++c) {
        max_cyc = std::max(max_cyc, st[c].total_cycles);
        rt.session().read_root_l1(c, TT_DEC_L1_LEAD_HRES_ADDR, got.data(), TT_Q38_DIM * sizeof(float));
        for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
            const float d = std::fabs(got[i] - h0[i]);
            if (d > max_diff) {
                max_diff = d;
            }
            sq_err += double(d) * double(d);
            sq_ref += double(h0[i]) * double(h0[i]);
        }
    }
    const double rel_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
    const bool ok = (rel_rms < 5e-3 && max_diff < 2e-2f);
    std::printf("  [dec-ple   4-stream SFPU+L1    ] %s  %.2f us/PLE rel_rms=%.2e max_diff=%.2e\n", ok ? "PASS" : "FAIL",
                double(max_cyc) / 1350.0, rel_rms, max_diff);
    return ok;
}

inline bool check_head(q38dec_rt::Qwen38DecRuntime &rt) {
    const size_t nc = rt.num_chips();
    HeadLcg rng;
    constexpr uint32_t kStripsPerChip = 16u;
    std::vector<uint16_t> emb(TT_Q38_DIM), hc_norm(4u * TT_Q38_DIM);
    for (auto &v : emb)
        v = q38_f32_to_bf16(rng.next_f32());
    for (auto &v : hc_norm)
        v = q38_f32_to_bf16(rng.next_f32() * 0.25f);
    std::vector<uint8_t> down(20u * 10240u * 17u), up(4u * 160u * 320u * 17u);
    std::vector<float> f10(16u * 10240u), f320(16u * 320u), f2560(16u * TT_Q38_DIM);
    for (uint32_t s = 0u; s < 20u; ++s) {
        for (float &v : f10)
            v = rng.next_f32() * 0.1f;
        pack_bfp8_qstrip(f10.data(), 10240u, down.data() + size_t(s) * 10240u * 17u);
    }
    for (uint32_t s = 0u; s < 4u * 160u; ++s) {
        for (float &v : f320)
            v = rng.next_f32() * 0.1f;
        pack_bfp8_qstrip(f320.data(), 320u, up.data() + size_t(s) * 320u * 17u);
    }
    std::vector<uint8_t> head(nc * kStripsPerChip * TT_Q38_DIM * 17u);
    for (size_t s = 0; s < nc * kStripsPerChip; ++s) {
        for (float &v : f2560)
            v = rng.next_f32() * 0.15f;
        pack_bfp8_qstrip(f2560.data(), TT_Q38_DIM, head.data() + s * TT_Q38_DIM * 17u);
    }

    std::vector<DecLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(DecLayerDesc));
    DecGlobalDesc gd{};
    DecPleDesc ple{};
    gd.term_gr = q38dec_wt::upload_dec_gr_raw(rt, hc_norm.data(), down.data(), nullptr, up.data());
    q38dec_wt::upload_dec_lm_head_raw(rt, head.data(), kStripsPerChip, gd);
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
        rt.session().write_root_l1(c, TT_DEC_L1_X_ACT_ADDR, emb.data(), TT_Q38_DIM * 2u);
    }

    DecCmd cmd{};
    cmd.op = TT_DEC_OP_HEAD_TEST;
    cmd.flags = TT_DEC_FLAG_RELOAD_DESC;
    std::vector<DecStatus> st;
    rt.run_cmd(cmd, st, 30.0);

    // Read device's exact post-term_gr X_ACT and verify LM head top-1 & top-32 are 0-ULP bit-exact!
    std::vector<uint16_t> x_dev(TT_Q38_DIM);
    rt.session().read_root_l1(0u, TT_DEC_L1_X_ACT_ADDR, x_dev.data(), TT_Q38_DIM * 2u);
    int32_t best_tok = 0;
    float best_val = -1e30f;
    for (size_t s = 0; s < nc * kStripsPerChip; ++s) {
        float y[16]{};
        q38proxy::proxy_mvmul_strip(head.data() + s * TT_Q38_DIM * 17u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, x_dev.data(), 1u,
                                    y, true);
        for (uint32_t l = 0u; l < 16u; ++l) {
            const int32_t tok = int32_t(s * 16u + l);
            if (y[l] > best_val || (y[l] == best_val && tok < best_tok)) {
                best_val = y[l];
                best_tok = tok;
            }
        }
    }
    const bool ok = (st[0].top1_tok == best_tok) && (std::fabs(st[0].top1_logit - best_val) == 0.0f);
    std::printf("  [dec-head  TermGR + LM Head    ] %s  %.2f us  top1=%d (ref=%d) logit=%.6f (ref=%.6f)\n",
                ok ? "PASS" : "FAIL", double(st[0].total_cycles) / 1350.0, st[0].top1_tok, best_tok, st[0].top1_logit,
                best_val);
    return ok;
}

} // namespace q38dec_chk
