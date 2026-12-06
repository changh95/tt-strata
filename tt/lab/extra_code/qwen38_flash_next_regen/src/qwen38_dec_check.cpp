// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Step 1 Micro-Gate & Step 2 Component Verification for Track 1 `brisc_qwen38_decode.cpp`.
#include "qwen38_dec_check.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "qwen38_dec_check_head.h"
#include "qwen38_dec_check_moe.h"
#include "qwen38_dec_check_qsa.h"
#include "qwen38_dec_fw.h"
#include "qwen38_dec_rt.h"
#include "qwen38_dec_weights.h"
#include "qwen38_math.h"
#include "qwen38_proxy.h"
#include "requant.h"

namespace q38dec_host {
const uint8_t brisc_qwen38_decode_program[] = {
#include "brisc_qwen38_decode.inc"
};
const size_t brisc_qwen38_decode_program_size = sizeof(brisc_qwen38_decode_program);
} // namespace q38dec_host

namespace {

using q38dec_host::brisc_qwen38_decode_program;

struct Lcg {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    uint32_t next_u32() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return uint32_t(s >> 32);
    }
    float next_f32() {
        return (float(int32_t(next_u32()) >> 8) / 8388608.0f) * 0.5f;
    }
};

bool check_ping(q38dec_rt::Qwen38DecRuntime &rt) {
    DecCmd cmd{};
    cmd.op = TT_DEC_OP_PING;
    std::vector<DecStatus> st;
    rt.run_cmd(cmd, st, 20.0);
    bool ok = true;
    for (size_t c = 0; c < rt.num_chips(); ++c) {
        if (uint32_t(st[c].top1_tok) != rt.num_helpers()) {
            ok = false;
        }
    }
    std::printf("  [dec-ping] %s (%zu chips, %u leads + %u helpers/chip)\n", ok ? "PASS" : "FAIL", rt.num_chips(),
                rt.num_leads(), rt.num_helpers());
    return ok;
}

bool check_pcie_rounds(q38dec_rt::Qwen38DecRuntime &rt, bool is_silicon) {
    struct Case {
        const char *name;
        uint32_t contribs;
        uint32_t piece;
        uint32_t repeats;
        uint32_t verify;
    };
    const uint32_t nh = rt.num_helpers();
    const std::vector<Case> cases = {
        {"verify-1x64B", 1u, 64u, is_silicon ? 200u : 8u, 1u},
        {"verify-8x64B", std::min(8u, nh), 64u, is_silicon ? 200u : 8u, 1u},
        {"verify-40x32B", std::min(40u, nh), 32u, is_silicon ? 200u : 8u, 1u},
        {"bench-1x16B", 1u, 16u, is_silicon ? 1000u : 8u, 0u},
        {"bench-1x640B", 1u, 640u, is_silicon ? 1000u : 8u, 0u},
        {"bench-40x32B(1280B)", std::min(40u, nh), 32u, is_silicon ? 1000u : 8u, 0u},
        {"bench-40x64B(2560B)", std::min(40u, nh), 64u, is_silicon ? 1000u : 8u, 0u},
        {"bench-110x32B(3520B)", std::min(110u, nh), 32u, is_silicon ? 1000u : 8u, 0u},
    };

    bool all_ok = true;
    for (const auto &tc : cases) {
        DecCmd cmd{};
        cmd.op = TT_DEC_OP_BENCH_ROUND;
        cmd.arg0 = tc.contribs;
        cmd.arg1 = tc.piece;
        cmd.arg2 = tc.repeats;
        cmd.arg3 = tc.verify;
        std::vector<DecStatus> st;
        rt.run_cmd(cmd, st, 30.0);
        uint32_t max_cyc = 0u, errs = 0u;
        for (size_t c = 0; c < rt.num_chips(); ++c) {
            max_cyc = std::max(max_cyc, st[c].total_cycles);
            errs += st[c].bench_errors;
        }
        const double us = double(max_cyc) / double(tc.repeats) / 1350.0;
        const bool ok = (errs == 0u);
        if (!ok) {
            all_ok = false;
        }
        std::printf("  [dec-round %-22s] %s  slice=%4uB/ch  lat=%6.2f us  errs=%u\n", tc.name, ok ? "PASS" : "FAIL",
                    tc.contribs * tc.piece, us, errs);
    }
    return all_ok;
}

bool check_dram_matvec(q38dec_rt::Qwen38DecRuntime &rt, bool is_silicon) {
    struct MatCase {
        const char *name;
        uint32_t cols;
        uint32_t strips;
        uint32_t wfmt;
    };
    const std::vector<MatCase> cases =
        is_silicon ? std::vector<MatCase>{{"verify-BFP8-LoFi-2560x256", 2560u, 16u, TT_Q38_WFMT_BFP8},
                                          {"verify-BFP4-LoFi-2560x256", 2560u, 16u, TT_Q38_WFMT_BFP4},
                                          {"verify-BFP4-LoFi-1280x256", 1280u, 16u, TT_Q38_WFMT_BFP4},
                                          {"verify-BFP4-tail1-144x64", 144u, 4u, TT_Q38_WFMT_BFP4},
                                          {"verify-BFP4-tail2-160x64", 160u, 4u, TT_Q38_WFMT_BFP4},
                                          {"verify-BFP4-tail3-176x64", 176u, 4u, TT_Q38_WFMT_BFP4},
                                          {"bw-BFP8-LoFi-LMHead-3880s", 2560u, 3880u, TT_Q38_WFMT_BFP8},
                                          {"bw-BFP4-LoFi-1792s", 2560u, 1792u, TT_Q38_WFMT_BFP4}}
                   : std::vector<MatCase>{{"verify-BFP8-LoFi-2560x256", 2560u, 16u, TT_Q38_WFMT_BFP8},
                                          {"verify-BFP4-LoFi-2560x256", 2560u, 16u, TT_Q38_WFMT_BFP4},
                                          {"verify-BFP4-tail1-144x64", 144u, 4u, TT_Q38_WFMT_BFP4},
                                          {"verify-BFP4-tail2-160x64", 160u, 4u, TT_Q38_WFMT_BFP4},
                                          {"verify-BFP4-tail3-176x64", 176u, 4u, TT_Q38_WFMT_BFP4}};

    Lcg rng;
    bool all_ok = true;
    for (const auto &tc : cases) {
        const uint32_t raw_sb = (tc.wfmt == TT_Q38_WFMT_BFP4) ? (tc.cols * 9u) : (tc.cols * 17u);
        const uint32_t sb = q38dec_rt::align64(raw_sb);
        const uint32_t per_ch = (tc.strips + 7u) / 8u;
        const uint32_t dram_addr = rt.alloc_dram_all_ch(per_ch * sb);

        std::vector<uint16_t> x_bf16(tc.cols);
        for (uint32_t k = 0u; k < tc.cols; ++k) {
            x_bf16[k] = q38_f32_to_bf16(rng.next_f32());
        }

        const bool do_verify = (tc.strips <= 32u);
        std::vector<uint8_t> packed_all(size_t(tc.strips) * raw_sb, 0u);
        if (do_verify) {
            std::vector<float> rows_f32(16u * tc.cols);
            for (uint32_t s = 0u; s < tc.strips; ++s) {
                for (float &v : rows_f32) {
                    v = rng.next_f32();
                }
                if (tc.wfmt == TT_Q38_WFMT_BFP4) {
                    pack_bfp4_strip(rows_f32.data(), tc.cols, packed_all.data() + size_t(s) * raw_sb);
                } else {
                    pack_bfp8_qstrip(rows_f32.data(), tc.cols, packed_all.data() + size_t(s) * raw_sb);
                }
            }
        } else {
            // Fast deterministic non-zero fill for pure DRAM BW sweep.
            for (size_t i = 0; i < packed_all.size(); i += 4u) {
                packed_all[i] = 0x7Fu;
            }
        }

        std::vector<uint8_t> ch_buf(size_t(per_ch) * sb, 0u);
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(ch_buf.begin(), ch_buf.end(), 0u);
            for (uint32_t q = 0u; q < per_ch; ++q) {
                const uint32_t s = q * 8u + ch;
                if (s < tc.strips) {
                    std::memcpy(ch_buf.data() + size_t(q) * sb, packed_all.data() + size_t(s) * raw_sb, raw_sb);
                }
            }
            for (size_t c = 0; c < rt.num_chips(); ++c) {
                rt.session().write_dram(c, ch, dram_addr, ch_buf.data(), ch_buf.size());
            }
        }

        for (size_t c = 0; c < rt.num_chips(); ++c) {
            rt.session().write_root_l1(c, TT_DEC_L1_X_ACT_ADDR, x_bf16.data(), x_bf16.size() * sizeof(uint16_t));
        }

        // Warmup + timed run for BW cases.
        DecCmd cmd{};
        cmd.op = TT_DEC_OP_BENCH_DRAM;
        cmd.arg0 = dram_addr;
        cmd.arg1 = tc.cols;
        cmd.arg2 = tc.strips;
        cmd.arg3 = tc.wfmt;
        cmd.arg4 = sb;
        std::vector<DecStatus> st;
        rt.run_cmd(cmd, st, 30.0);
        if (!do_verify) {
            rt.run_cmd(cmd, st, 30.0);
        }

        uint32_t max_cyc = 0u;
        for (size_t c = 0; c < rt.num_chips(); ++c) {
            max_cyc = std::max(max_cyc, st[c].total_cycles);
        }
        const double bytes_chip = double(tc.strips) * double(sb);
        const double sec = double(max_cyc) / 1.35e9;
        const double gbps = (sec > 0.0) ? (bytes_chip / sec / 1e9) : 0.0;

        bool ok = true;
        uint32_t bit_diffs = 0u;
        float max_diff = 0.0f;
        if (do_verify) {
            std::vector<float> ref(tc.strips * 16u, 0.0f);
            for (uint32_t s = 0u; s < tc.strips; ++s) {
                q38proxy::proxy_mvmul_strip(packed_all.data() + size_t(s) * raw_sb, tc.cols, tc.wfmt, x_bf16.data(), 1u,
                                            ref.data() + s * 16u, true);
            }
            std::vector<float> got(tc.strips * 16u, 0.0f);
            for (size_t c = 0; c < rt.num_chips(); ++c) {
                rt.session().read_root_l1(c, TT_DEC_L1_EXTRA_ADDR, got.data(), got.size() * sizeof(float));
                for (size_t i = 0; i < ref.size(); ++i) {
                    uint32_t u_got = 0u, u_ref = 0u;
                    std::memcpy(&u_got, &got[i], 4u);
                    std::memcpy(&u_ref, &ref[i], 4u);
                    if (u_got != u_ref) {
                        ++bit_diffs;
                    }
                    const float d = std::fabs(got[i] - ref[i]);
                    if (d > max_diff) {
                        max_diff = d;
                    }
                }
            }
            ok = (bit_diffs == 0u);
            if (!ok) {
                all_ok = false;
            }
        }
        std::printf("  [dec-dram  %-28s] %s  %.2f ms  %6.1f GB/s/chip (bit_diffs=%u max_diff=%.2e) [per-chip cyc:",
                    tc.name, ok ? "PASS" : "FAIL", sec * 1e3, gbps, bit_diffs, max_diff);
        for (size_t c = 0; c < rt.num_chips(); ++c) {
            std::printf(" %u", st[c].total_cycles);
        }
        std::printf("]\n");
    }
    return all_ok;
}

bool check_gr(q38dec_rt::Qwen38DecRuntime &rt) {
    Lcg rng;
    std::vector<uint16_t> emb(TT_Q38_DIM);
    for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
        emb[i] = q38_f32_to_bf16(rng.next_f32());
    }

    struct GrSynth {
        std::vector<uint16_t> hc_norm;
        std::vector<uint8_t> down_bfp8;
        std::vector<uint16_t> inject_bf16;
        std::vector<uint8_t> up_bfp8;
    };
    auto make_gr = [&]() {
        GrSynth g;
        g.hc_norm.resize(4u * TT_Q38_DIM);
        for (auto &v : g.hc_norm) {
            v = q38_f32_to_bf16(rng.next_f32() * 0.25f);
        }
        g.down_bfp8.resize(20u * 10240u * 17u);
        std::vector<float> tmp(16u * 10240u);
        for (uint32_t s = 0u; s < 20u; ++s) {
            for (float &v : tmp) {
                v = rng.next_f32() * 0.1f;
            }
            pack_bfp8_qstrip(tmp.data(), 10240u, g.down_bfp8.data() + size_t(s) * 10240u * 17u);
        }
        g.inject_bf16.resize(4u * 10240u);
        for (auto &v : g.inject_bf16) {
            v = q38_f32_to_bf16(rng.next_f32() * 0.1f);
        }
        g.up_bfp8.resize(4u * 160u * 320u * 17u);
        std::vector<float> utmp(16u * 320u);
        for (uint32_t s = 0u; s < 4u * 160u; ++s) {
            for (float &v : utmp) {
                v = rng.next_f32() * 0.1f;
            }
            pack_bfp8_qstrip(utmp.data(), 320u, g.up_bfp8.data() + size_t(s) * 320u * 17u);
        }
        return g;
    };

    const GrSynth g0 = make_gr();
    const GrSynth g1 = make_gr();
    std::vector<DecLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(DecLayerDesc));
    DecGlobalDesc gd{};
    DecPleDesc ple{};
    layers[0].attn_gr = q38dec_wt::upload_dec_gr_raw(rt, g0.hc_norm.data(), g0.down_bfp8.data(), g0.inject_bf16.data(),
                                                     g0.up_bfp8.data());
    layers[0].mlp_gr = q38dec_wt::upload_dec_gr_raw(rt, g1.hc_norm.data(), g1.down_bfp8.data(), g1.inject_bf16.data(),
                                                    g1.up_bfp8.data());
    for (size_t c = 0; c < rt.num_chips(); ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
        rt.session().write_root_l1(c, TT_DEC_L1_X_ACT_ADDR, emb.data(), emb.size() * sizeof(uint16_t));
    }

    // Host reference for GR #1 (read) -> GR #2 (fused write + read):
    auto run_gr_ref = [&](const GrSynth &g, std::vector<std::vector<float>> &h_res, const std::vector<uint16_t> *sub_in,
                          const float *prev_inj, std::vector<uint16_t> &x_out, float out_inj[4]) {
        std::vector<uint16_t> norm_all(4u * TT_Q38_DIM);
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (sub_in && prev_inj) {
                const float cf = 2.0f * q38_sigmoid(0.25f * prev_inj[s]);
                for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                    h_res[s][i] = q38_bf16_to_f32(q38_f32_to_bf16(h_res[s][i] + cf * q38_bf16_to_f32((*sub_in)[i])));
                }
            }
            float sq = 0.0f;
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                sq += h_res[s][i] * h_res[s][i];
            }
            const float ir = q38_rsqrtf(sq / float(TT_Q38_DIM) + 1e-6f);
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                norm_all[s * TT_Q38_DIM + i] =
                    q38_f32_to_bf16(h_res[s][i] * ir * (1.0f + q38_bf16_to_f32(g.hc_norm[s * TT_Q38_DIM + i])));
            }
        }
        std::vector<uint16_t> ctrl(320u);
        for (uint32_t s = 0u; s < 20u; ++s) {
            float sum[16]{};
            for (uint32_t p = 0u; p < 5u; ++p) {
                float pf[16]{};
                q38proxy::proxy_mvmul_strip(g.down_bfp8.data() + size_t(s) * 10240u * 17u + size_t(p) * 2048u * 17u,
                                            2048u, TT_Q38_WFMT_BFP8, norm_all.data() + p * 2048u, 1u, pf, true);
                for (uint32_t i = 0u; i < 16u; ++i) {
                    sum[i] += pf[i];
                }
            }
            for (uint32_t i = 0u; i < 16u; ++i) {
                ctrl[s * 16u + i] = q38_f32_to_bf16(q38_silu(sum[i] * 0.25f));
            }
        }
        std::vector<float> inj_f32(16u * 10240u, 0.0f);
        for (uint32_t s = 0u; s < 4u; ++s) {
            for (uint32_t k = 0u; k < 10240u; ++k) {
                inj_f32[s * 10240u + k] = q38_bf16_to_f32(g.inject_bf16[s * 10240u + k]);
            }
        }
        std::vector<uint8_t> inj_strip(10240u * 17u);
        pack_bfp8_qstrip(inj_f32.data(), 10240u, inj_strip.data());
        float isum[16]{};
        for (uint32_t p = 0u; p < 5u; ++p) {
            float pf[16]{};
            q38proxy::proxy_mvmul_strip(inj_strip.data() + size_t(p) * 2048u * 17u, 2048u, TT_Q38_WFMT_BFP8,
                                        norm_all.data() + p * 2048u, 1u, pf, true);
            for (uint32_t i = 0u; i < 16u; ++i) {
                isum[i] += pf[i];
            }
        }
        for (uint32_t s = 0u; s < 4u; ++s) {
            out_inj[s] = isum[s];
        }
        x_out.assign(TT_Q38_DIM, 0u);
        for (uint32_t b = 0u; b < 160u; ++b) {
            float acc[16]{};
            for (uint32_t s = 0u; s < 4u; ++s) {
                float gf[16]{};
                q38proxy::proxy_mvmul_strip(g.up_bfp8.data() + size_t(s * 160u + b) * 320u * 17u, 320u,
                                            TT_Q38_WFMT_BFP8, ctrl.data(), 1u, gf, true);
                for (uint32_t l = 0u; l < 16u; ++l) {
                    acc[l] += 0.25f * q38_sigmoid(gf[l]) * q38_bf16_to_f32(norm_all[s * TT_Q38_DIM + b * 16u + l]);
                }
            }
            for (uint32_t l = 0u; l < 16u; ++l) {
                x_out[b * 16u + l] = q38_f32_to_bf16(acc[l]);
            }
        }
    };

    std::vector<std::vector<float>> h_res(4u, std::vector<float>(TT_Q38_DIM));
    for (uint32_t s = 0u; s < 4u; ++s) {
        for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
            h_res[s][i] = q38_bf16_to_f32(emb[i]);
        }
    }
    std::vector<uint16_t> ref1, ref2;
    float inj1[4]{}, inj2[4]{};
    run_gr_ref(g0, h_res, nullptr, nullptr, ref1, inj1);
    run_gr_ref(g1, h_res, &ref1, inj1, ref2, inj2);

    DecCmd cmd{};
    cmd.op = TT_DEC_OP_GR_TEST;
    cmd.flags = TT_DEC_FLAG_RELOAD_DESC;
    cmd.layer_start = 0u;
    cmd.arg0 = 1u; // run GR #1 + fused Write+Read GR #2!
    std::vector<DecStatus> st;
    rt.run_cmd(cmd, st, 30.0);

    std::vector<uint16_t> got(TT_Q38_DIM);
    float max_diff = 0.0f;
    double sq_err = 0.0, sq_ref = 0.0;
    for (size_t c = 0; c < rt.num_chips(); ++c) {
        rt.session().read_root_l1(c, TT_DEC_L1_X_ACT_ADDR, got.data(), got.size() * sizeof(uint16_t));
        for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
            const float g = q38_bf16_to_f32(got[i]);
            const float r = q38_bf16_to_f32(ref2[i]);
            const float d = std::fabs(g - r);
            if (d > max_diff) {
                max_diff = d;
            }
            sq_err += double(d) * double(d);
            sq_ref += double(r) * double(r);
        }
    }
    const double rel_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
    uint32_t max_cyc = 0u;
    for (size_t c = 0; c < rt.num_chips(); ++c) {
        max_cyc = std::max(max_cyc, st[c].total_cycles);
    }
    const double us_per_gr = double(max_cyc) / 2.0 / 1350.0;
    const bool ok = (rel_rms < 5e-3 && max_diff < 2e-2f);
    std::printf("  [dec-gr    2x fused Read+Write ] %s  %.2f us/GR  rel_rms=%.2e  max_diff=%.2e\n",
                ok ? "PASS" : "FAIL", us_per_gr, rel_rms, max_diff);
    return ok;
}

bool check_gdn(q38dec_rt::Qwen38DecRuntime &rt) {
    const size_t nc = rt.num_chips();
    Lcg rng;
    constexpr uint32_t kProjSb = TT_Q38_DIM * 17u;
    const uint32_t out_k = uint32_t(nc) * TT_Q38_GDN_V_DIM; // 1536 (1ch) or 6144 (4ch)

    std::vector<std::vector<uint8_t>> proj_c(nc, std::vector<uint8_t>(258u * kProjSb));
    std::vector<const uint8_t *> proj_p(nc);
    std::vector<std::vector<uint16_t>> cw_c(nc, std::vector<uint16_t>(TT_Q38_GDN_QKV_DIM * 4u));
    std::vector<const uint16_t *> cw_p(nc);
    std::vector<std::vector<uint8_t>> p0_c(nc, std::vector<uint8_t>(384u, 0u));
    std::vector<const uint8_t *> p0_p(nc);

    std::vector<float> ftmp(16u * TT_Q38_DIM);
    uint16_t norm_w[128];
    for (uint32_t d = 0u; d < 128u; ++d) {
        norm_w[d] = q38_f32_to_bf16(0.5f + rng.next_f32() * 0.25f);
    }
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t s = 0u; s < 258u; ++s) {
            for (float &v : ftmp) {
                v = rng.next_f32() * 0.1f;
            }
            pack_bfp8_qstrip(ftmp.data(), TT_Q38_DIM, proj_c[c].data() + size_t(s) * kProjSb);
        }
        proj_p[c] = proj_c[c].data();
        for (auto &v : cw_c[c]) {
            v = q38_f32_to_bf16(rng.next_f32() * 0.25f);
        }
        cw_p[c] = cw_c[c].data();
        float al[12], db[12];
        for (uint32_t h = 0u; h < 12u; ++h) {
            al[h] = -1.0f + rng.next_f32();
            db[h] = rng.next_f32() * 0.5f;
        }
        std::memcpy(p0_c[c].data(), al, 48u);
        std::memcpy(p0_c[c].data() + 48u, db, 48u);
        std::memcpy(p0_c[c].data() + 96u, norm_w, 256u);
        p0_p[c] = p0_c[c].data();
    }

    std::vector<uint8_t> out_bfp8(160u * out_k * 17u);
    std::vector<float> oftmp(16u * out_k);
    for (uint32_t s = 0u; s < 160u; ++s) {
        for (float &v : oftmp) {
            v = rng.next_f32() * 0.1f;
        }
        pack_bfp8_qstrip(oftmp.data(), out_k, out_bfp8.data() + size_t(s) * out_k * 17u);
    }

    std::vector<DecLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(DecLayerDesc));
    DecGlobalDesc gd{};
    DecPleDesc ple{};
    layers[0].is_qsa = 0u;
    layers[0].sub_idx = 0u;
    q38dec_wt::upload_dec_gdn_raw(rt, proj_p, out_bfp8.data(), cw_p, p0_p, layers[0]);
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
    }

    // Stateful host proxy across 3 sequential tokens (proves L1 conv1d + L1 FP32 expm1 state!):
    std::vector<std::vector<float>> conv_hist(nc, std::vector<float>(TT_Q38_GDN_QKV_DIM * 3u, 0.0f));
    std::vector<std::vector<float>> gdn_state(nc, std::vector<float>(12u * 128u * 128u, 0.0f));

    double max_rel_rms = 0.0;
    float max_diff = 0.0f;
    uint32_t last_cyc = 0u;
    for (uint32_t step = 0u; step < 3u; ++step) {
        std::vector<uint16_t> x_in(TT_Q38_DIM);
        for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
            x_in[i] = q38_f32_to_bf16(rng.next_f32());
        }
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_root_l1(c, TT_DEC_L1_X_ACT_ADDR, x_in.data(), x_in.size() * sizeof(uint16_t));
        }

        // Reference step:
        std::vector<uint16_t> gated_all(out_k, 0u);
        for (size_t c = 0; c < nc; ++c) {
            std::vector<uint16_t> qkv(2560u), z(1536u), ab(32u);
            for (uint32_t s = 0u; s < 258u; ++s) {
                float pf[16]{};
                q38proxy::proxy_mvmul_strip(proj_c[c].data() + size_t(s) * kProjSb, TT_Q38_DIM, TT_Q38_WFMT_BFP8,
                                            x_in.data(), 1u, pf, true);
                for (uint32_t l = 0u; l < 16u; ++l) {
                    const uint16_t b = q38proxy::pack_f32_to_bf16_bh(pf[l]);
                    if (s < 160u) {
                        qkv[s * 16u + l] = b;
                    } else if (s < 256u) {
                        z[(s - 160u) * 16u + l] = b;
                    } else {
                        ab[(s - 256u) * 16u + l] = b;
                    }
                }
            }
            for (uint32_t ch = 0u; ch < 2560u; ++ch) {
                const uint16_t *w = cw_c[c].data() + ch * 4u;
                float *hp = conv_hist[c].data() + ch * 3u;
                const float s3 = q38_bf16_to_f32(qkv[ch]);
                const float acc = hp[0] * q38_bf16_to_f32(w[0]) + hp[1] * q38_bf16_to_f32(w[1]) +
                                  hp[2] * q38_bf16_to_f32(w[2]) + s3 * q38_bf16_to_f32(w[3]);
                qkv[ch] = q38_f32_to_bf16(q38_silu(acc));
                hp[0] = hp[1];
                hp[1] = hp[2];
                hp[2] = s3;
            }
            const auto *al = (const float *)p0_c[c].data();
            const auto *db = (const float *)(p0_c[c].data() + 48u);
            for (uint32_t vh = 0u; vh < 12u; ++vh) {
                const uint32_t qkh = vh / 3u;
                float qv[128], kv[128], qsq = 0.0f, ksq = 0.0f;
                for (uint32_t d = 0u; d < 128u; ++d) {
                    qv[d] = q38_bf16_to_f32(qkv[qkh * 128u + d]);
                    kv[d] = q38_bf16_to_f32(qkv[512u + qkh * 128u + d]);
                    qsq += qv[d] * qv[d];
                    ksq += kv[d] * kv[d];
                }
                const float iq = q38_rsqrtf(qsq + 1e-6f) * 0.08838834764831845f;
                const float ik = q38_rsqrtf(ksq + 1e-6f);
                for (uint32_t d = 0u; d < 128u; ++d) {
                    qv[d] *= iq;
                    kv[d] *= ik;
                }
                const float log_d = -q38_expf(al[vh]) * q38_softplus(q38_bf16_to_f32(ab[vh]) + db[vh]);
                const float am1 = q38_expm1f(log_d);
                const float beta = q38_sigmoid(q38_bf16_to_f32(ab[16u + vh]));
                float *S = gdn_state[c].data() + vh * 128u * 128u;
                float out_h[128], osq = 0.0f;
                for (uint32_t vc = 0u; vc < 128u; ++vc) {
                    float pred = 0.0f;
                    for (uint32_t kd = 0u; kd < 128u; ++kd) {
                        S[vc * 128u + kd] = __builtin_fmaf(am1, S[vc * 128u + kd], S[vc * 128u + kd]);
                        pred = __builtin_fmaf(kv[kd], S[vc * 128u + kd], pred);
                    }
                    const float delta = (q38_bf16_to_f32(qkv[1024u + vh * 128u + vc]) - pred) * beta;
                    float o = 0.0f;
                    for (uint32_t kd = 0u; kd < 128u; ++kd) {
                        S[vc * 128u + kd] = __builtin_fmaf(kv[kd], delta, S[vc * 128u + kd]);
                        o = __builtin_fmaf(qv[kd], S[vc * 128u + kd], o);
                    }
                    out_h[vc] = o;
                    osq += o * o;
                }
                const float ir = q38_rsqrtf(osq / 128.0f + 1e-6f);
                for (uint32_t vc = 0u; vc < 128u; ++vc) {
                    const float n = out_h[vc] * ir * q38_bf16_to_f32(norm_w[vc]);
                    gated_all[c * 1536u + vh * 128u + vc] =
                        q38_f32_to_bf16(n * q38_sigmoid(q38_bf16_to_f32(z[vh * 128u + vc])));
                }
            }
        }
        std::vector<uint16_t> ref_out(TT_Q38_DIM);
        const uint32_t half_k = out_k / 2u;
        std::vector<uint8_t> hs0(half_k * 17u), hs1(half_k * 17u);
        for (uint32_t s = 0u; s < 160u; ++s) {
            q38wt::slice_strip_cols_contig(out_bfp8.data() + size_t(s) * out_k * 17u, out_k / 16u, TT_Q38_WFMT_BFP8, 0u,
                                           half_k / 16u, hs0.data());
            q38wt::slice_strip_cols_contig(out_bfp8.data() + size_t(s) * out_k * 17u, out_k / 16u, TT_Q38_WFMT_BFP8,
                                           half_k / 16u, half_k / 16u, hs1.data());
            float p0[16]{}, p1[16]{};
            q38proxy::proxy_mvmul_strip(hs0.data(), half_k, TT_Q38_WFMT_BFP8, gated_all.data(), 1u, p0, true);
            q38proxy::proxy_mvmul_strip(hs1.data(), half_k, TT_Q38_WFMT_BFP8, gated_all.data() + half_k, 1u, p1, true);
            for (uint32_t l = 0u; l < 16u; ++l) {
                ref_out[s * 16u + l] = q38_f32_to_bf16(p0[l] + p1[l]);
            }
        }

        DecCmd cmd{};
        cmd.op = TT_DEC_OP_GDN_TEST;
        cmd.layer_start = 0u;
        cmd.flags = (step == 0u) ? (TT_DEC_FLAG_RELOAD_DESC | TT_DEC_FLAG_RESET_STATE) : 0u;
        std::vector<DecStatus> st;
        rt.run_cmd(cmd, st, 30.0);

        last_cyc = 0u;
        std::vector<uint16_t> got(TT_Q38_DIM);
        double sq_err = 0.0, sq_ref = 0.0;
        for (size_t c = 0; c < nc; ++c) {
            last_cyc = std::max(last_cyc, st[c].total_cycles);
            rt.session().read_root_l1(c, TT_DEC_L1_X_ACT_ADDR, got.data(), got.size() * sizeof(uint16_t));
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                const float g = q38_bf16_to_f32(got[i]);
                const float r = q38_bf16_to_f32(ref_out[i]);
                const float d = std::fabs(g - r);
                if (d > max_diff) {
                    max_diff = d;
                }
                sq_err += double(d) * double(d);
                sq_ref += double(r) * double(r);
            }
        }
        max_rel_rms = std::max(max_rel_rms, std::sqrt(sq_err / std::max(sq_ref, 1e-12)));
    }

    const bool ok = (max_rel_rms < 1e-3 && max_diff < 5e-3f);
    std::printf("  [dec-gdn   3-step L1 stateful  ] %s  %.2f us/GDN rel_rms=%.2e  max_diff=%.2e\n",
                ok ? "PASS" : "FAIL", double(last_cyc) / 1350.0, max_rel_rms, max_diff);
    return ok;
}

} // namespace

bool run_qwen38_dec_check(TtFirmwareBackend backend, const char *sim_path, size_t chips, const char *only) {
    const bool is_silicon = (backend == TtFirmwareBackend::silicon);
    q38dec_rt::Qwen38DecRuntime rt;
    rt.open(backend, sim_path, chips, brisc_qwen38_decode_program, sizeof(brisc_qwen38_decode_program));

    auto want = [&](const char *name) { return !only || std::string(only) == name; };
    bool ok = true;
    if (want("ping")) {
        ok &= check_ping(rt);
    }
    if (want("round")) {
        ok &= check_pcie_rounds(rt, is_silicon);
    }
    if (want("dram")) {
        ok &= check_dram_matvec(rt, is_silicon);
    }
    if (want("gr")) {
        ok &= check_gr(rt);
    }
    if (want("gdn")) {
        ok &= check_gdn(rt);
    }
    if (want("qsa4096")) {
        ok &= q38dec_chk::check_qsa4096(rt);
    }
    if (want("moe")) {
        ok &= q38dec_chk::check_moe(rt);
    }
    if (want("ple")) {
        ok &= q38dec_chk::check_ple(rt);
    }
    if (want("head")) {
        ok &= q38dec_chk::check_head(rt);
    }
    std::printf("qwen38-dec-check (%s, %zu chips): %s\n", is_silicon ? "silicon" : "ttsim", chips,
                ok ? "ALL PASS" : "FAILED");
    return ok;
}
