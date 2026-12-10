// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Step 2d MoE verification (BF16/BFP8/BFP4 router + BFP8/BFP4 shared expert + 512 routed BFP4 experts), and the runtime
// expert count E / top-k K of Q-L B1b (E = 64..512, K = 1..10).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "qwen38_dec_fw.h"
#include "qwen38_dec_rt.h"
#include "qwen38_dec_weights_moe.h"
#include "qwen38_math.h"
#include "qwen38_proxy.h"
#include "requant.h"

namespace q38dec_chk {

struct MoeLcg {
    uint64_t s = 0xD1B54A32D192ED03ull;
    uint32_t next_u32() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return uint32_t(s >> 32);
    }
    float next_f32() {
        return (float(int32_t(next_u32()) >> 8) / 8388608.0f) * 0.5f;
    }
};

// n_wt = the experts with weights: 32 (the router biases the top-k into experts 0..31: a fast synthetic upload) or n_exp
// (every expert has weights and the router rows are plain random, so the routes spread over all E experts and groups).
inline bool check_moe_variant(q38dec_rt::Qwen38DecRuntime &rt, const char *label, uint32_t router_wfmt,
                              uint32_t sh_wfmt, uint32_t seed_off, uint32_t n_exp = 512u, uint32_t top_k = 10u,
                              uint32_t n_wt = 32u) {
    const size_t nc = rt.num_chips();
    MoeLcg rng;
    rng.s += seed_off;
    const uint32_t kNumExp = n_wt;
    const bool biased = (n_wt < n_exp);
    const uint32_t n_exp_s = n_exp / 16u, rtr_s = n_exp_s + 1u;
    const uint32_t dn_k = uint32_t(nc) * TT_Q38_MOE_INTER_CHIP; // 640 (4ch) or 160 (1ch)

    std::vector<uint16_t> x_in(TT_Q38_DIM);
    for (auto &v : x_in) {
        v = q38_f32_to_bf16(rng.next_f32());
    }

    // Router [n_exp, 2560]: biased: experts 0..31 up so top-10 always lands inside [0..31] (fast synth packing!).
    std::vector<uint16_t> rtr_bf16(size_t(n_exp) * TT_Q38_DIM, 0u);
    for (uint32_t e = 0u; e < (biased ? kNumExp : n_exp); ++e) {
        for (uint32_t k = 0u; k < TT_Q38_DIM; ++k) {
            const float sign = (biased && k < 64u) ? (q38_bf16_to_f32(x_in[k]) >= 0.0f ? 1.0f : -1.0f) : 0.0f;
            const float bias = biased ? sign * (0.05f + 0.002f * float(e)) : 0.0f;
            rtr_bf16[size_t(e) * TT_Q38_DIM + k] = q38_f32_to_bf16(rng.next_f32() * 0.08f + bias);
        }
    }
    std::vector<uint16_t> sh_gate_bf16(TT_Q38_DIM);
    for (auto &v : sh_gate_bf16) {
        v = q38_f32_to_bf16(rng.next_f32() * 0.1f);
    }

    const uint32_t sh_gu_strips = uint32_t(nc) * 10u;
    std::vector<uint8_t> sh_g(sh_gu_strips * TT_Q38_DIM * 17u), sh_u(sh_gu_strips * TT_Q38_DIM * 17u);
    std::vector<uint8_t> sh_d(160u * dn_k * 17u);
    std::vector<float> f2560(16u * TT_Q38_DIM), fdn(16u * dn_k);
    for (uint32_t s = 0u; s < sh_gu_strips; ++s) {
        for (float &v : f2560) {
            v = rng.next_f32() * 0.1f;
        }
        pack_bfp8_qstrip(f2560.data(), TT_Q38_DIM, sh_g.data() + size_t(s) * TT_Q38_DIM * 17u);
        for (float &v : f2560) {
            v = rng.next_f32() * 0.1f;
        }
        pack_bfp8_qstrip(f2560.data(), TT_Q38_DIM, sh_u.data() + size_t(s) * TT_Q38_DIM * 17u);
    }
    for (uint32_t s = 0u; s < 160u; ++s) {
        for (float &v : fdn) {
            v = rng.next_f32() * 0.1f;
        }
        pack_bfp8_qstrip(fdn.data(), dn_k, sh_d.data() + size_t(s) * dn_k * 17u);
    }

    const uint32_t e_gu_strips = uint32_t(nc) * 20u;
    std::vector<uint8_t> egu(size_t(kNumExp) * e_gu_strips * TT_Q38_DIM * 9u);
    std::vector<uint8_t> edn(size_t(kNumExp) * 160u * dn_k * 9u);
    // Many experts: fill the BFP4 strips with signed pseudo-random bytes and exponent 122 (no float packing; both sides
    // read the same bytes). Each BFP4 strip is 2048-column chunks of [16 x tiles exponent bytes][16 x tiles x 8 nibble bytes].
    auto fill_bfp4_bytes = [&](uint8_t *strip, uint32_t cols) {
        for (uint32_t k = 0u; k < cols; k += 2048u) {
            const uint32_t ct = std::min(2048u, cols - k) / 16u;
            uint8_t *ck = strip + size_t(k) * 9u;
            std::memset(ck, 122, ct * 16u);
            for (uint32_t j = ct * 16u; j < ct * 144u; ++j) {
                ck[j] = uint8_t(rng.next_u32() >> 24) | 0x11u;
            }
        }
    };
    for (uint32_t e = 0u; e < kNumExp && kNumExp > 64u; ++e) {
        for (uint32_t s = 0u; s < e_gu_strips; ++s) {
            fill_bfp4_bytes(egu.data() + (size_t(e) * e_gu_strips + s) * TT_Q38_DIM * 9u, TT_Q38_DIM);
        }
        for (uint32_t s = 0u; s < 160u; ++s) {
            fill_bfp4_bytes(edn.data() + (size_t(e) * 160u + s) * dn_k * 9u, dn_k);
        }
    }
    for (uint32_t e = 0u; e < kNumExp && kNumExp <= 64u; ++e) {
        for (uint32_t s = 0u; s < e_gu_strips; ++s) {
            for (float &v : f2560) {
                v = rng.next_f32() * 0.1f;
            }
            pack_bfp4_strip(f2560.data(), TT_Q38_DIM, egu.data() + (size_t(e) * e_gu_strips + s) * TT_Q38_DIM * 9u);
        }
        for (uint32_t s = 0u; s < 160u; ++s) {
            for (float &v : fdn) {
                v = rng.next_f32() * 0.1f;
            }
            pack_bfp4_strip(fdn.data(), dn_k, edn.data() + (size_t(e) * 160u + s) * dn_k * 9u);
        }
    }

    std::vector<DecLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(DecLayerDesc));
    DecGlobalDesc gd{};
    DecPleDesc ple{};
    q38dec_wt::upload_dec_moe_raw(rt, rtr_bf16.data(), sh_gate_bf16.data(), sh_g.data(), sh_u.data(), sh_d.data(),
                                  egu.data(), edn.data(), router_wfmt, sh_wfmt, layers[0], kNumExp, n_exp, top_k);
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
        rt.session().write_root_l1(c, TT_DEC_L1_X_ACT_ADDR, x_in.data(), x_in.size() * sizeof(uint16_t));
    }

    // Exact bit-accurate host proxy matching router_wfmt + sh_wfmt + 2 K-halves:
    std::vector<uint16_t> r33(size_t(rtr_s) * 16u * TT_Q38_DIM, 0u);
    std::memcpy(r33.data(), rtr_bf16.data(), size_t(n_exp) * TT_Q38_DIM * 2u);
    std::memcpy(r33.data() + size_t(n_exp) * TT_Q38_DIM, sh_gate_bf16.data(), TT_Q38_DIM * 2u);
    float logits[528]{};
    const uint32_t rhb = (router_wfmt == TT_Q38_WFMT_BFP4)   ? (1280u * 9u)
                         : (router_wfmt == TT_Q38_WFMT_BFP8) ? (1280u * 17u)
                                                             : (1280u * 32u);
    std::vector<uint16_t> hb16(16u * 1280u);
    std::vector<float> hf32(16u * 1280u);
    std::vector<uint8_t> pk(rhb);
    for (uint32_t s = 0u; s < rtr_s; ++s) {
        float acc[16]{};
        for (uint32_t half = 0u; half < 2u; ++half) {
            for (uint32_t r = 0u; r < 16u; ++r) {
                std::memcpy(hb16.data() + r * 1280u, r33.data() + size_t(s * 16u + r) * TT_Q38_DIM + half * 1280u,
                            1280u * 2u);
            }
            if (router_wfmt == TT_Q38_WFMT_BF16) {
                pack_bf16_tensix_rows(hb16.data(), 1280u, pk.data());
            } else {
                for (size_t i = 0; i < 16u * 1280u; ++i) {
                    hf32[i] = q38_bf16_to_f32(hb16[i]);
                }
                if (router_wfmt == TT_Q38_WFMT_BFP4) {
                    pack_bfp4_strip(hf32.data(), 1280u, pk.data());
                } else {
                    pack_bfp8_qstrip(hf32.data(), 1280u, pk.data());
                }
            }
            float p[16]{};
            q38proxy::proxy_mvmul_strip(pk.data(), 1280u, router_wfmt, x_in.data() + half * 1280u, 1u, p, true);
            for (uint32_t i = 0u; i < 16u; ++i) {
                acc[i] += p[i];
            }
        }
        std::memcpy(logits + s * 16u, acc, 64u);
    }
    uint32_t top_i[10]{};
    float top_v[10]{};
    for (uint32_t k = 0u; k < 10u; ++k) {
        top_v[k] = -1e30f;
    }
    for (uint32_t e = 0u; e < n_exp; ++e) {
        const float v = logits[e];
        if (v > top_v[9]) {
            uint32_t pos = 9u;
            while (pos > 0u && v > top_v[pos - 1u]) {
                top_v[pos] = top_v[pos - 1u];
                top_i[pos] = top_i[pos - 1u];
                --pos;
            }
            top_v[pos] = v;
            top_i[pos] = e;
        }
    }
    // Softmax over the top_k routes only; the device's down_proj sums routes [0, k_split) and [k_split, K) + shared apart.
    float tw[10]{}, tsum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        tw[k] = q38_expf(top_v[k] - top_v[0]);
        tsum += tw[k];
    }
    for (uint32_t k = 0u; k < top_k; ++k) {
        tw[k] *= q38_recipf(tsum);
    }
    const uint32_t k_split = (top_k > 1u) ? ((top_k + 2u) >> 1) : 1u;
    const float sh_gate = q38_sigmoid(logits[n_exp]);

    std::vector<uint8_t> sh_g_use = sh_g, sh_u_use = sh_u, sh_d_use = sh_d;
    if (sh_wfmt == TT_Q38_WFMT_BFP4) {
        q38dec_wt::requant_bfp8_to_bfp4(sh_g.data(), sh_gu_strips, TT_Q38_DIM, sh_g_use);
        q38dec_wt::requant_bfp8_to_bfp4(sh_u.data(), sh_gu_strips, TT_Q38_DIM, sh_u_use);
        q38dec_wt::requant_bfp8_to_bfp4(sh_d.data(), 160u, dn_k, sh_d_use);
    }
    const uint32_t sh_gu_sb = (sh_wfmt == TT_Q38_WFMT_BFP4) ? (TT_Q38_DIM * 9u) : (TT_Q38_DIM * 17u);
    const uint32_t sh_dn_sb = (sh_wfmt == TT_Q38_WFMT_BFP4) ? (dn_k * 9u) : (dn_k * 17u);

    std::vector<std::vector<uint16_t>> swi(top_k + 1u, std::vector<uint16_t>(dn_k));
    const uint32_t src_half = uint32_t(nc) * 10u;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const uint32_t e = top_i[k];
        for (uint32_t s = 0u; s < src_half; ++s) {
            float gf[16]{}, uf[16]{};
            q38proxy::proxy_mvmul_strip(egu.data() + (size_t(e) * e_gu_strips + s) * TT_Q38_DIM * 9u, TT_Q38_DIM,
                                        TT_Q38_WFMT_BFP4, x_in.data(), 1u, gf, true);
            q38proxy::proxy_mvmul_strip(egu.data() + (size_t(e) * e_gu_strips + src_half + s) * TT_Q38_DIM * 9u,
                                        TT_Q38_DIM, TT_Q38_WFMT_BFP4, x_in.data(), 1u, uf, true);
            for (uint32_t l = 0u; l < 16u; ++l) {
                swi[k][s * 16u + l] = q38_f32_to_bf16(q38_silu(gf[l]) * uf[l]);
            }
        }
    }
    for (uint32_t s = 0u; s < src_half; ++s) {
        float gf[16]{}, uf[16]{};
        q38proxy::proxy_mvmul_strip(sh_g_use.data() + size_t(s) * sh_gu_sb, TT_Q38_DIM, sh_wfmt, x_in.data(), 1u, gf,
                                    true);
        q38proxy::proxy_mvmul_strip(sh_u_use.data() + size_t(s) * sh_gu_sb, TT_Q38_DIM, sh_wfmt, x_in.data(), 1u, uf,
                                    true);
        for (uint32_t l = 0u; l < 16u; ++l) {
            swi[top_k][s * 16u + l] = q38_f32_to_bf16(q38_silu(gf[l]) * uf[l] * sh_gate);
        }
    }

    std::vector<uint16_t> ref_out(TT_Q38_DIM);
    for (uint32_t b = 0u; b < 160u; ++b) {
        float acc0[16]{}, acc1[16]{};
        for (uint32_t k = 0u; k < top_k; ++k) {
            float y[16]{};
            q38proxy::proxy_mvmul_strip(edn.data() + (size_t(top_i[k]) * 160u + b) * dn_k * 9u, dn_k, TT_Q38_WFMT_BFP4,
                                        swi[k].data(), 1u, y, true);
            float *dst = (k < k_split) ? acc0 : acc1;
            for (uint32_t l = 0u; l < 16u; ++l) {
                dst[l] += tw[k] * y[l];
            }
        }
        float ys[16]{};
        q38proxy::proxy_mvmul_strip(sh_d_use.data() + size_t(b) * sh_dn_sb, dn_k, sh_wfmt, swi[top_k].data(), 1u, ys,
                                    true);
        for (uint32_t l = 0u; l < 16u; ++l) {
            acc1[l] += ys[l];
            ref_out[b * 16u + l] = q38_f32_to_bf16(acc0[l] + acc1[l]);
        }
    }

    DecCmd cmd{};
    cmd.op = TT_DEC_OP_MOE_TEST;
    cmd.layer_start = 0u;
    cmd.flags = TT_DEC_FLAG_RELOAD_DESC;
    std::vector<DecStatus> st;
    rt.run_cmd(cmd, st, 60.0);

    bool top_ok = true;
    for (uint32_t k = 0u; k < 10u; ++k) {
        if (st[0].moe_top_experts[k] != ((k < top_k) ? top_i[k] : 0u)) {
            top_ok = false;
        }
    }
    uint32_t max_cyc = 0u;
    float max_diff = 0.0f;
    double sq_err = 0.0, sq_ref = 0.0;
    std::vector<uint16_t> got(TT_Q38_DIM);
    for (size_t c = 0; c < nc; ++c) {
        max_cyc = std::max(max_cyc, st[c].total_cycles);
        rt.session().read_root_l1(c, TT_DEC_L1_X_ACT_ADDR, got.data(), got.size() * sizeof(uint16_t));
        for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
            const float r = q38_bf16_to_f32(ref_out[i]);
            const float d = std::fabs(q38_bf16_to_f32(got[i]) - r);
            if (d > max_diff) {
                max_diff = d;
            }
            sq_err += double(d) * double(d);
            sq_ref += double(r) * double(r);
        }
    }
    const double rel_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
    const bool ok = top_ok && (rel_rms < 5e-3);
    if (!ok) {
        std::printf("    top_dev=[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u] top_ref=[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u]\n",
                    st[0].moe_top_experts[0], st[0].moe_top_experts[1], st[0].moe_top_experts[2],
                    st[0].moe_top_experts[3], st[0].moe_top_experts[4], st[0].moe_top_experts[5],
                    st[0].moe_top_experts[6], st[0].moe_top_experts[7], st[0].moe_top_experts[8],
                    st[0].moe_top_experts[9], top_i[0], top_i[1], top_i[2], top_i[3], top_i[4], top_i[5], top_i[6],
                    top_i[7], top_i[8], top_i[9]);
    }
    std::printf("  [dec-moe   %-28s] %s  %.2f us/MoE top10=%s rel_rms=%.2e max_diff=%.2e\n", label,
                ok ? "PASS" : "FAIL", double(max_cyc) / 1350.0, top_ok ? "EXACT" : "DIFF", rel_rms, max_diff);
    return ok;
}

inline bool check_moe(q38dec_rt::Qwen38DecRuntime &rt) {
    bool ok = true;
    ok &= check_moe_variant(rt, "rtr=BFP4 sh=BFP4", TT_Q38_WFMT_BFP4, TT_Q38_WFMT_BFP4, 33u);
    ok &= check_moe_variant(rt, "rtr=BF16 sh=BFP8", TT_Q38_WFMT_BF16, TT_Q38_WFMT_BFP8, 0u);
    ok &= check_moe_variant(rt, "rtr=BFP8 sh=BFP4", TT_Q38_WFMT_BFP8, TT_Q38_WFMT_BFP4, 17u);
    // Q-L B1b: runtime E / K. Silicon gives every expert weights (routes spread over all groups); ttsim keeps 32.
    const bool sil = rt.session().is_silicon();
    struct EkCase {
        const char *label;
        uint32_t rtr, sh, seed, e, k;
    };
    const EkCase ek[] = {
        {"E=512 K=8 rtr=BF16 sh=BFP8", TT_Q38_WFMT_BF16, TT_Q38_WFMT_BFP8, 41u, 512u, 8u},
        {"E=256 K=8 rtr=BF16 sh=BFP8", TT_Q38_WFMT_BF16, TT_Q38_WFMT_BFP8, 43u, 256u, 8u},
        {"E=256 K=8 rtr=BFP8 sh=BFP4", TT_Q38_WFMT_BFP8, TT_Q38_WFMT_BFP4, 47u, 256u, 8u},
        {"E=192 K=9 rtr=BF16 sh=BFP8", TT_Q38_WFMT_BF16, TT_Q38_WFMT_BFP8, 53u, 192u, 9u},
        {"E=128 K=3 rtr=BFP4 sh=BFP4", TT_Q38_WFMT_BFP4, TT_Q38_WFMT_BFP4, 59u, 128u, 3u},
        {"E=320 K=4 rtr=BF16 sh=BFP8", TT_Q38_WFMT_BF16, TT_Q38_WFMT_BFP8, 71u, 320u, 4u},
        {"E=64 K=1 rtr=BF16 sh=BFP8", TT_Q38_WFMT_BF16, TT_Q38_WFMT_BFP8, 61u, 64u, 1u},
        {"E=64 K=2 rtr=BFP8 sh=BFP8", TT_Q38_WFMT_BFP8, TT_Q38_WFMT_BFP8, 67u, 64u, 2u},
    };
    for (const auto &c : ek) {
        const uint32_t n_wt = (sil && c.e < 512u) ? c.e : 32u;
        ok &= check_moe_variant(rt, c.label, c.rtr, c.sh, c.seed, c.e, c.k, n_wt);
    }
    return ok;
}

} // namespace q38dec_chk
