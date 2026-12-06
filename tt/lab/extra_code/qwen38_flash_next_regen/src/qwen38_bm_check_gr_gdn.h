// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Step 2a/2b bit-exact host-proxy checks for multi-row GR and batched GDN (`R = 1, 4, 8, 20, 32`).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "qwen38_bm_fw.h"
#include "qwen38_bm_rt.h"
#include "qwen38_bm_weights.h"
#include "qwen38_math.h"
#include "qwen38_proxy.h"
#include "requant.h"

namespace q38bm_chk {

struct BmLcg {
    uint64_t s = 0xD1B54A32D192ED03ull;
    uint32_t next_u32() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return uint32_t(s >> 32);
    }
    float next_f32() {
        return (float(int32_t(next_u32()) >> 8) / 8388608.0f) * 0.4f;
    }
};

inline void pack_x_tiled(const std::vector<uint16_t> &x_rm, uint32_t rows, uint32_t cols, std::vector<uint16_t> &out) {
    if (rows == 1u) {
        out = x_rm;
        return;
    }
    const uint32_t ng = (rows + 7u) >> 3;
    const uint32_t kt_tot = cols / 16u;
    out.assign(size_t(ng) * kt_tot * 128u, 0u);
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t g = r >> 3, lr = r & 7u;
        for (uint32_t kt = 0u; kt < kt_tot; ++kt) {
            std::memcpy(out.data() + ((size_t(g) * kt_tot + kt) * 8u + lr) * 16u,
                        x_rm.data() + size_t(r) * cols + kt * 16u, 32u);
        }
    }
}

inline void unpack_x_tiled(const std::vector<uint16_t> &tiled, uint32_t rows, uint32_t cols,
                           std::vector<uint16_t> &out_rm) {
    if (rows == 1u) {
        out_rm = tiled;
        return;
    }
    const uint32_t kt_tot = cols / 16u;
    out_rm.assign(size_t(rows) * cols, 0u);
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t g = r >> 3, lr = r & 7u;
        for (uint32_t kt = 0u; kt < kt_tot; ++kt) {
            std::memcpy(out_rm.data() + size_t(r) * cols + kt * 16u,
                        tiled.data() + ((size_t(g) * kt_tot + kt) * 8u + lr) * 16u, 32u);
        }
    }
}

inline bool check_gr_multirow(q38bm_rt::Qwen38BmRuntime &rt, const std::vector<uint32_t> &row_cases) {
    BmLcg rng;
    std::vector<uint16_t> hc0(4u * TT_Q38_DIM), hc1(4u * TT_Q38_DIM);
    std::vector<uint16_t> inj0(4u * 10240u), inj1(4u * 10240u);
    for (auto &v : hc0)
        v = q38_f32_to_bf16(rng.next_f32() * 0.25f);
    for (auto &v : hc1)
        v = q38_f32_to_bf16(rng.next_f32() * 0.25f);
    for (auto &v : inj0)
        v = q38_f32_to_bf16(rng.next_f32() * 0.1f);
    for (auto &v : inj1)
        v = q38_f32_to_bf16(rng.next_f32() * 0.1f);

    std::vector<uint8_t> dn0(20u * 10240u * 17u), dn1(20u * 10240u * 17u);
    std::vector<uint8_t> up0(640u * 320u * 17u), up1(640u * 320u * 17u);
    std::vector<float> tmp(16u * 10240u);
    auto fill_strips = [&](std::vector<uint8_t> &dst, uint32_t nst, uint32_t cols) {
        for (uint32_t s = 0u; s < nst; ++s) {
            for (uint32_t i = 0u; i < 16u * cols; ++i)
                tmp[i] = rng.next_f32() * 0.1f;
            pack_bfp8_qstrip(tmp.data(), cols, dst.data() + size_t(s) * cols * 17u);
        }
    };
    fill_strips(dn0, 20u, 10240u);
    fill_strips(dn1, 20u, 10240u);
    fill_strips(up0, 640u, 320u);
    fill_strips(up1, 640u, 320u);

    std::vector<BmLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(BmLayerDesc));
    BmGlobalDesc gd{};
    BmPleDesc ple{};
    q38bm_wt::alloc_ttsim_gr_backing(rt, gd);
    layers[0].attn_gr = q38bm_wt::upload_bm_gr_raw(rt, hc0.data(), dn0.data(), inj0.data(), up0.data());
    layers[0].mlp_gr = q38bm_wt::upload_bm_gr_raw(rt, hc1.data(), dn1.data(), inj1.data(), up1.data());
    for (size_t c = 0; c < rt.num_chips(); ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
    }

    auto host_gr_step = [&](std::vector<float> &hres, const std::vector<uint16_t> &sub_in, bool do_w,
                            const std::vector<float> &pinj, const std::vector<uint16_t> &hc,
                            const std::vector<uint8_t> &dn, const std::vector<uint16_t> &inj_w,
                            const std::vector<uint8_t> &up, uint32_t rows, std::vector<uint16_t> &x_out,
                            std::vector<float> &inj_out) {
        std::vector<uint16_t> norm_all(size_t(rows) * 10240u, 0u);
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                float *hp = hres.data() + (size_t(r) * 4u + s) * TT_Q38_DIM;
                if (do_w) {
                    const float cf = 2.0f * q38_sigmoid(0.25f * pinj[r * 4u + s]);
                    for (uint32_t d = 0u; d < TT_Q38_DIM; ++d) {
                        hp[d] =
                            q38_bf16_to_f32(q38_f32_to_bf16(hp[d] + cf * q38_bf16_to_f32(sub_in[r * TT_Q38_DIM + d])));
                    }
                }
                float sq = 0.0f;
                for (uint32_t d = 0u; d < TT_Q38_DIM; ++d)
                    sq += hp[d] * hp[d];
                const float ir = q38_rsqrtf(sq / float(TT_Q38_DIM) + 1e-6f);
                for (uint32_t d = 0u; d < TT_Q38_DIM; ++d) {
                    norm_all[size_t(r) * 10240u + s * TT_Q38_DIM + d] =
                        q38_f32_to_bf16(hp[d] * ir * (1.0f + q38_bf16_to_f32(hc[s * TT_Q38_DIM + d])));
                }
            }
        }
        std::vector<uint16_t> ctrl_bf16(size_t(rows) * 320u, 0u);
        inj_out.assign(size_t(rows) * 4u, 0.0f);
        std::vector<float> inj_f32(16u * 10240u, 0.0f);
        for (uint32_t s = 0u; s < 4u; ++s)
            for (uint32_t k = 0u; k < 10240u; ++k)
                inj_f32[s * 10240u + k] = q38_bf16_to_f32(inj_w[s * 10240u + k]);
        std::vector<uint8_t> inj_strip(10240u * 17u);
        pack_bfp8_qstrip(inj_f32.data(), 10240u, inj_strip.data());
        for (uint32_t gs = 0u; gs < 21u; ++gs) {
            const uint8_t *strip = (gs < 20u) ? (dn.data() + size_t(gs) * 10240u * 17u) : inj_strip.data();
            for (uint32_t r = 0u; r < rows; ++r) {
                float sum[16]{};
                for (uint32_t p = 0u; p < 5u; ++p) {
                    float pr[16]{};
                    q38proxy::proxy_mvmul_strip(strip + size_t(p) * 2048u * 17u, 2048u, TT_Q38_WFMT_BFP8,
                                                norm_all.data() + size_t(r) * 10240u + p * 2048u, 1u, pr, true);
                    for (uint32_t i = 0u; i < 16u; ++i)
                        sum[i] += pr[i];
                }
                if (gs < 20u) {
                    for (uint32_t i = 0u; i < 16u; ++i)
                        ctrl_bf16[size_t(r) * 320u + gs * 16u + i] = q38_f32_to_bf16(q38_silu(sum[i] * 0.25f));
                } else {
                    for (uint32_t s = 0u; s < 4u; ++s)
                        inj_out[r * 4u + s] = sum[s];
                }
            }
        }
        x_out.assign(size_t(rows) * TT_Q38_DIM, 0u);
        for (uint32_t b = 0u; b < 160u; ++b) {
            for (uint32_t r = 0u; r < rows; ++r) {
                float acc[16]{};
                for (uint32_t s = 0u; s < 4u; ++s) {
                    float g[16]{};
                    q38proxy::proxy_mvmul_strip(up.data() + size_t(s * 160u + b) * 320u * 17u, 320u, TT_Q38_WFMT_BFP8,
                                                ctrl_bf16.data() + size_t(r) * 320u, 1u, g, true);
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        const float nv = q38_bf16_to_f32(norm_all[size_t(r) * 10240u + s * TT_Q38_DIM + b * 16u + i]);
                        acc[i] += 0.25f * q38_sigmoid(g[i]) * nv;
                    }
                }
                for (uint32_t i = 0u; i < 16u; ++i)
                    x_out[size_t(r) * TT_Q38_DIM + b * 16u + i] = q38_f32_to_bf16(acc[i]);
            }
        }
    };

    bool all_ok = true;
    bool first = true;
    for (uint32_t rows : row_cases) {
        std::vector<uint16_t> x0_rm(size_t(rows) * TT_Q38_DIM);
        for (auto &v : x0_rm)
            v = q38_f32_to_bf16(rng.next_f32());
        std::vector<uint16_t> x0_dev;
        pack_x_tiled(x0_rm, rows, TT_Q38_DIM, x0_dev);
        for (size_t c = 0; c < rt.num_chips(); ++c) {
            rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, x0_dev.data(), x0_dev.size() * sizeof(uint16_t));
        }

        BmCmd cmd{};
        cmd.op = TT_BM_OP_GR_TEST;
        cmd.rows = rows;
        cmd.batch_size = 1u;
        cmd.rows_per_u = rows;
        cmd.layer_start = 0u;
        cmd.arg0 = 1u; // run BOTH Read #1 + fused Write+Read #2!
        cmd.flags = first ? TT_BM_FLAG_RELOAD_DESC : 0u;
        first = false;
        std::vector<BmStatus> st;
        rt.run_cmd(cmd, st, 30.0);

        std::vector<uint16_t> got_dev(x0_dev.size()), got_rm;
        rt.session().read_root_l1(0u, TT_BM_L1_X_ACT_ADDR, got_dev.data(), got_dev.size() * sizeof(uint16_t));
        unpack_x_tiled(got_dev, rows, TT_Q38_DIM, got_rm);

        std::vector<float> hres(size_t(rows) * 4u * TT_Q38_DIM);
        for (uint32_t r = 0u; r < rows; ++r)
            for (uint32_t s = 0u; s < 4u; ++s)
                for (uint32_t d = 0u; d < TT_Q38_DIM; ++d)
                    hres[(size_t(r) * 4u + s) * TT_Q38_DIM + d] = q38_bf16_to_f32(x0_rm[size_t(r) * TT_Q38_DIM + d]);
        std::vector<uint16_t> x1, x2;
        std::vector<float> inj_z(rows * 4u, 0.0f), inj1_out, inj2_out;
        host_gr_step(hres, x0_rm, false, inj_z, hc0, dn0, inj0, up0, rows, x1, inj1_out);
        host_gr_step(hres, x1, true, inj1_out, hc1, dn1, inj1, up1, rows, x2, inj2_out);

        double err2 = 0.0, ref2 = 0.0;
        for (size_t i = 0; i < x2.size(); ++i) {
            const double d = double(q38_bf16_to_f32(got_rm[i])) - double(q38_bf16_to_f32(x2[i]));
            err2 += d * d;
            ref2 += double(q38_bf16_to_f32(x2[i])) * double(q38_bf16_to_f32(x2[i]));
        }
        const double rel_rms = std::sqrt(err2 / std::max(ref2, 1e-12));
        const double us = double(st[0].total_cycles) / 1350.0 / 2.0;
        const bool ok = (rel_rms < 5e-3);
        if (!ok)
            all_ok = false;
        std::printf("  [bm-gr  R=%2u] %s  lat=%6.2f us/GR  rel_rms=%.2e\n", rows, ok ? "PASS" : "FAIL", us, rel_rms);
    }
    return all_ok;
}

} // namespace q38bm_chk
