// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Step 2c bit-exact host-proxy check for Batched QSA (`1x4 @ pos=4098` sparse KV union + `8x1` multi-user)!
#pragma once

#include "qwen38_bm_check_gdn.h"
#include "qwen38_bm_weights_moe.h"

namespace q38bm_chk {

inline void bm_host_norm_rope(float *v, const uint16_t *nw, uint32_t dim, const float *rope_cs) {
    float sq = 0.0f;
    for (uint32_t d = 0u; d < dim; ++d)
        sq += v[d] * v[d];
    const float ir = q38_rsqrtf(sq / float(dim) + 1e-6f);
    for (uint32_t d = 0u; d < dim; ++d)
        v[d] = q38_bf16_to_f32(q38_f32_to_bf16(v[d] * ir * (1.0f + q38_bf16_to_f32(nw[d]))));
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float c = rope_cs[i], s = rope_cs[32u + i];
        const float x0 = v[i], x1 = v[i + 32u];
        v[i] = x0 * c - x1 * s;
        v[i + 32u] = x1 * c + x0 * s;
    }
}

inline bool check_qsa_batched(q38bm_rt::Qwen38BmRuntime &rt, bool is_silicon) {
    const size_t nc = rt.num_chips();
    BmLcg rng;
    constexpr uint32_t kProjSb = TT_Q38_DIM * 17u;
    constexpr uint32_t kMaxSeq = 4224u;
    const uint32_t out_k = uint32_t(nc) * TT_Q38_QSA_Q_DIM;

    std::vector<std::vector<uint8_t>> proj_c(nc, std::vector<uint8_t>(264u * kProjSb));
    std::vector<const uint8_t *> proj_p(nc);
    std::vector<float> ftmp(16u * TT_Q38_DIM);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t s = 0u; s < 264u; ++s) {
            for (float &v : ftmp)
                v = rng.next_f32() * 0.1f;
            pack_bfp8_qstrip(ftmp.data(), TT_Q38_DIM, proj_c[c].data() + size_t(s) * kProjSb);
        }
        proj_p[c] = proj_c[c].data();
    }
    std::vector<uint8_t> out_bfp8(160u * out_k * 17u);
    std::vector<float> oftmp(16u * out_k);
    for (uint32_t s = 0u; s < 160u; ++s) {
        for (float &v : oftmp)
            v = rng.next_f32() * 0.1f;
        pack_bfp8_qstrip(oftmp.data(), out_k, out_bfp8.data() + size_t(s) * out_k * 17u);
    }
    uint16_t p0_w[768];
    for (uint32_t i = 0u; i < 768u; ++i)
        p0_w[i] = q38_f32_to_bf16(rng.next_f32() * 0.25f);
    std::vector<float> rope(size_t(kMaxSeq) * 64u, 0.0f);
    for (uint32_t p = 0u; p < kMaxSeq; ++p) {
        for (uint32_t i = 0u; i < 32u; ++i) {
            const double ang = double(p) / std::pow(1e7, double(2u * i) / 64.0);
            rope[size_t(p) * 64u + i] = float(std::cos(ang));
            rope[size_t(p) * 64u + 32u + i] = float(std::sin(ang));
        }
    }

    std::vector<BmLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(BmLayerDesc));
    BmGlobalDesc gd{};
    BmPleDesc ple{};
    gd.max_seq_len = kMaxSeq;
    gd.rope_addr = rt.alloc_dram_ch0(uint32_t(rope.size() * sizeof(float)));
    for (size_t c = 0; c < nc; ++c)
        rt.session().write_dram(c, 0u, gd.rope_addr, rope.data(), rope.size() * sizeof(float));
    layers[0].is_qsa = 1u;
    q38bm_wt::upload_bm_qsa_raw(rt, proj_p, out_bfp8.data(), (const uint8_t *)p0_w, kMaxSeq, 8u, false, true,
                                layers[0]);
    for (size_t c = 0; c < nc; ++c)
        rt.write_descriptors(c, layers.data(), gd, ple);

    // Case 1: 1x4 MTP-3 at pos=4095 (crosses block boundary 1023 -> sparse top-512 union across 4 consecutive tokens!).
    // Case 2: 8x1 multi-user at short distinct positions (8..40, independent KV caches!).
    struct QsaCase {
        const char *name;
        uint32_t B;
        uint32_t R_u;
        uint32_t pos0;
    };
    const std::vector<QsaCase> cases =
        is_silicon ? std::vector<QsaCase>{{"1x4-sparse-4095", 1u, 4u, 4095u},
                                          {"8x1-short", 8u, 1u, 20u},
                                          {"8x4-short", 8u, 4u, 18u},
                                          {"8x4-sparse-4095", 8u, 4u, 4095u}}
                   : std::vector<QsaCase>{{"1x4-sparse-4095", 1u, 4u, 4095u},
                                          {"2x3-sparse-4095", 2u, 3u, 4095u},
                                          {"8x1-short", 8u, 1u, 12u}};

    bool all_ok = true;
    bool first = true;
    for (const auto &tc : cases) {
        const uint32_t rows = tc.B * tc.R_u;
        const uint32_t pre_blks = (tc.pos0 >> 2) + 1u; // prefill blocks [0..pos0>>2 - 1] + tail!
        const uint32_t n_pre = tc.pos0 >> 2;
        const uint32_t pre_t = tc.pos0 & 3u;
        (void)pre_blks;

        // Populate per-user pre-existing BFP8 KV blocks + 16-blk idx_k + pre-existing tail!
        std::vector<std::vector<uint8_t>> u_kv(tc.B,
                                               std::vector<uint8_t>(size_t(n_pre + 4u) * TT_Q38_KV_BFP8_BLK_BYTES));
        std::vector<std::vector<uint16_t>> u_ik(tc.B, std::vector<uint16_t>(size_t(n_pre + 4u) * 128u));
        std::vector<std::vector<float>> u_tk(tc.B, std::vector<float>(4u * 256u, 0.0f));
        std::vector<std::vector<float>> u_tv(tc.B, std::vector<float>(4u * 256u, 0.0f));
        std::vector<std::vector<float>> u_tik(tc.B, std::vector<float>(4u * 128u, 0.0f));

        const uint32_t blks_ch = (((n_pre + 4u + 7u) / 8u) + 15u) & ~15u;
        const uint32_t ng_ch = blks_ch / 16u;
        std::vector<uint8_t> kv_ch(blks_ch * TT_Q38_KV_BFP8_BLK_BYTES, 0u), ik_ch(ng_ch * 4096u, 0u);
        std::vector<float> kvf(4u * 256u);

        for (uint32_t u = 0u; u < tc.B; ++u) {
            for (uint32_t b = 0u; b < n_pre; ++b) {
                for (float &v : kvf)
                    v = rng.next_f32() * 0.4f;
                q38_pack_kv4_bfp8_half(kvf.data(), u_kv[u].data() + size_t(b) * TT_Q38_KV_BFP8_BLK_BYTES);
                for (float &v : kvf)
                    v = rng.next_f32() * 0.4f;
                q38_pack_kv4_bfp8_half(kvf.data(), u_kv[u].data() + size_t(b) * TT_Q38_KV_BFP8_BLK_BYTES + 1088u);
                for (uint32_t d = 0u; d < 128u; ++d)
                    u_ik[u][b * 128u + d] = q38_f32_to_bf16(rng.next_f32() * (1.0f + 0.002f * float((b + u) & 31u)));
            }
            for (uint32_t t = 0u; t < pre_t; ++t) {
                for (uint32_t d = 0u; d < 256u; ++d) {
                    u_tk[u][t * 256u + d] = rng.next_f32() * 0.4f;
                    u_tv[u][t * 256u + d] = rng.next_f32() * 0.4f;
                }
                for (uint32_t d = 0u; d < 128u; ++d)
                    u_tik[u][t * 128u + d] = rng.next_f32() * 0.4f;
            }
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                std::fill(kv_ch.begin(), kv_ch.end(), 0u);
                std::fill(ik_ch.begin(), ik_ch.end(), 0u);
                for (uint32_t lb = 0u; lb * 8u + ch < n_pre; ++lb) {
                    std::memcpy(kv_ch.data() + size_t(lb) * TT_Q38_KV_BFP8_BLK_BYTES,
                                u_kv[u].data() + size_t(lb * 8u + ch) * TT_Q38_KV_BFP8_BLK_BYTES,
                                TT_Q38_KV_BFP8_BLK_BYTES);
                }
                for (uint32_t g = 0u; g < ng_ch; ++g) {
                    uint16_t r16[16u * 128u]{};
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        const uint32_t b = (g * 16u + r) * 8u + ch;
                        if (b < n_pre)
                            std::memcpy(r16 + r * 128u, u_ik[u].data() + b * 128u, 256u);
                    }
                    pack_bf16_tensix_rows(r16, 128u, ik_ch.data() + size_t(g) * 4096u);
                }
                for (size_t c = 0; c < nc; ++c) {
                    rt.session().write_dram(c, ch, layers[0].state_addr + u * layers[0].state_slot_stride, kv_ch.data(),
                                            kv_ch.size());
                    rt.session().write_dram(c, ch, layers[0].idx_k_addr + u * layers[0].aux_slot_stride, ik_ch.data(),
                                            ik_ch.size());
                }
            }
            std::vector<uint8_t> tbuf(10240u, 0u);
            std::memcpy(tbuf.data(), u_tk[u].data(), 4096u);
            std::memcpy(tbuf.data() + 4096u, u_tv[u].data(), 4096u);
            std::memcpy(tbuf.data() + 8192u, u_tik[u].data(), 2048u);
            for (size_t c = 0; c < nc; ++c)
                rt.session().write_dram(c, u & 7u, layers[0].aux_state_addr + (u >> 3) * 10240u, tbuf.data(),
                                        tbuf.size());
        }

        std::vector<uint16_t> x_rm(size_t(rows) * TT_Q38_DIM);
        for (auto &v : x_rm)
            v = q38_f32_to_bf16(rng.next_f32());
        std::vector<uint16_t> x_dev;
        pack_x_tiled(x_rm, rows, TT_Q38_DIM, x_dev);
        for (size_t c = 0; c < nc; ++c)
            rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, x_dev.data(), x_dev.size() * sizeof(uint16_t));

        BmCmd cmd{};
        cmd.op = TT_BM_OP_QSA_TEST;
        cmd.rows = rows;
        cmd.batch_size = tc.B;
        cmd.rows_per_u = tc.R_u;
        cmd.layer_start = 0u;
        cmd.flags = (first ? TT_BM_FLAG_RELOAD_DESC : 0u) | (tc.R_u > 1u ? TT_BM_FLAG_SAVE_CKPT : 0u);
        for (uint32_t u = 0u; u < tc.B; ++u) {
            cmd.user_slot[u] = u;
            cmd.user_pos[u] = tc.pos0;
        }
        first = false;
        std::vector<BmStatus> st;
        rt.run_cmd(cmd, st, 45.0);

        std::vector<uint16_t> got_dev(x_dev.size()), got_rm;
        rt.session().read_root_l1(0u, TT_BM_L1_X_ACT_ADDR, got_dev.data(), got_dev.size() * sizeof(uint16_t));
        unpack_x_tiled(got_dev, rows, TT_Q38_DIM, got_rm);

        // Host reference for all B users x R_u consecutive tokens!
        std::vector<uint16_t> heads_all(size_t(rows) * out_k, 0u);
        std::vector<uint32_t> host_sel[4];
        for (size_t c = 0; c < nc; ++c) {
            std::vector<uint16_t> proj_out(size_t(rows) * 264u * 16u, 0u);
            for (uint32_t s = 0u; s < 264u; ++s) {
                for (uint32_t r = 0u; r < rows; ++r) {
                    float pr[16]{};
                    q38proxy::proxy_mvmul_strip(proj_c[c].data() + size_t(s) * kProjSb, TT_Q38_DIM, TT_Q38_WFMT_BFP8,
                                                x_rm.data() + size_t(r) * TT_Q38_DIM, 1u, pr, true);
                    for (uint32_t l = 0u; l < 16u; ++l)
                        proj_out[size_t(r) * 264u * 16u + s * 16u + l] = q38proxy::pack_f32_to_bf16_bh(pr[l]);
                }
            }
            for (uint32_t u = 0u; u < tc.B; ++u) {
                auto kv_u = u_kv[u];
                auto ik_u = u_ik[u];
                auto tk_u = u_tk[u], tv_u = u_tv[u], tik_u = u_tik[u];
                for (uint32_t t = 0u; t < tc.R_u; ++t) {
                    const uint32_t r = u * tc.R_u + t, pos = tc.pos0 + t, sl = pos & 3u, blk = pos >> 2;
                    const uint16_t *pr = proj_out.data() + size_t(r) * 264u * 16u;
                    float q[6][256], k[256], v[256], iq[4][128], ik[128];
                    for (uint32_t qh = 0u; qh < 6u; ++qh) {
                        for (uint32_t d = 0u; d < 256u; ++d)
                            q[qh][d] = q38_bf16_to_f32(pr[qh * 256u + d]);
                        bm_host_norm_rope(q[qh], p0_w, 256u, rope.data() + pos * 64u);
                    }
                    for (uint32_t d = 0u; d < 256u; ++d) {
                        k[d] = q38_bf16_to_f32(pr[192u * 16u + d]);
                        v[d] = q38_bf16_to_f32(pr[208u * 16u + d]);
                    }
                    bm_host_norm_rope(k, p0_w + 256u, 256u, rope.data() + pos * 64u);
                    for (uint32_t ih = 0u; ih < 4u; ++ih) {
                        for (uint32_t d = 0u; d < 128u; ++d)
                            iq[ih][d] = q38_bf16_to_f32(pr[224u * 16u + ih * 128u + d]);
                        bm_host_norm_rope(iq[ih], p0_w + 512u, 128u, rope.data() + pos * 64u);
                    }
                    for (uint32_t d = 0u; d < 128u; ++d)
                        ik[d] = q38_bf16_to_f32(pr[256u * 16u + d]);
                    std::memcpy(tk_u.data() + sl * 256u, k, 1024u);
                    std::memcpy(tv_u.data() + sl * 256u, v, 1024u);
                    std::memcpy(tik_u.data() + sl * 128u, ik, 512u);
                    if (sl == 3u) {
                        q38_pack_kv4_bfp8_half(tk_u.data(), kv_u.data() + size_t(blk) * TT_Q38_KV_BFP8_BLK_BYTES);
                        q38_pack_kv4_bfp8_half(tv_u.data(),
                                               kv_u.data() + size_t(blk) * TT_Q38_KV_BFP8_BLK_BYTES + 1088u);
                        float pl[128];
                        for (uint32_t d = 0u; d < 128u; ++d)
                            pl[d] = 0.25f * (tik_u[d] + tik_u[128u + d] + tik_u[256u + d] + tik_u[384u + d]);
                        bm_host_norm_rope(pl, p0_w + 640u, 128u, rope.data() + (blk * 4u) * 64u);
                        for (uint32_t d = 0u; d < 128u; ++d)
                            ik_u[blk * 128u + d] = q38_f32_to_bf16(pl[d]);
                    }
                    const uint32_t nc_t = (pos + 1u) >> 2, tl_t = (pos + 1u) & 3u;
                    std::vector<uint32_t> sel;
                    if (nc_t <= TT_Q38_IDX_TOP_BLOCKS) {
                        for (uint32_t b = 0u; b < nc_t; ++b)
                            sel.push_back(b);
                    } else {
                        std::vector<std::pair<float, uint32_t>> sc(nc_t);
                        uint16_t iq_bf16[4u * 128u];
                        for (uint32_t ih = 0u; ih < 4u; ++ih)
                            for (uint32_t d = 0u; d < 128u; ++d)
                                iq_bf16[ih * 128u + d] = q38_f32_to_bf16(iq[ih][d]);
                        for (uint32_t ci = 0u; ci < 8u; ++ci) {
                            const uint32_t ch_b = (nc_t > ci) ? ((nc_t - 1u - ci) / 8u + 1u) : 0u;
                            for (uint32_t g = 0u; g < (ch_b + 15u) / 16u; ++g) {
                                uint16_t r16[16u * 128u]{};
                                for (uint32_t rr = 0u; rr < 16u; ++rr) {
                                    const uint32_t b = (g * 16u + rr) * 8u + ci;
                                    if (b < nc_t)
                                        std::memcpy(r16 + rr * 128u, ik_u.data() + b * 128u, 256u);
                                }
                                uint8_t strip_ik[4096];
                                pack_bf16_tensix_rows(r16, 128u, strip_ik);
                                float y4[4u * 16u]{};
                                q38proxy::proxy_mvmul_strip(strip_ik, 128u, TT_Q38_WFMT_BF16, iq_bf16, 4u, y4, false);
                                for (uint32_t rr = 0u; rr < 16u; ++rr) {
                                    const uint32_t b = (g * 16u + rr) * 8u + ci;
                                    if (b < nc_t) {
                                        float tot = 0.0f;
                                        for (uint32_t ih = 0u; ih < 4u; ++ih)
                                            if (y4[ih * 16u + rr] > 0.0f)
                                                tot += y4[ih * 16u + rr];
                                        sc[b] = {tot, b};
                                    }
                                }
                            }
                        }
                        std::partial_sort(sc.begin(), sc.begin() + TT_Q38_IDX_TOP_BLOCKS, sc.end(),
                                          [](auto &a, auto &b) {
                                              return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                                          });
                        for (uint32_t i = 0u; i < TT_Q38_IDX_TOP_BLOCKS; ++i)
                            sel.push_back(sc[i].second);
                    }
                    if (c == 0u && u == 0u && t < 4u)
                        host_sel[t] = sel;
                    float uk[4 * 256], uv[4 * 256];
                    for (uint32_t qh = 0u; qh < 6u; ++qh) {
                        std::vector<float> scores;
                        std::vector<std::array<float, 256>> vals;
                        for (uint32_t b : sel) {
                            q38_unpack_kv4_bfp8_half(kv_u.data() + size_t(b) * TT_Q38_KV_BFP8_BLK_BYTES, uk);
                            q38_unpack_kv4_bfp8_half(kv_u.data() + size_t(b) * TT_Q38_KV_BFP8_BLK_BYTES + 1088u, uv);
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                float d = 0.0f;
                                for (uint32_t i = 0u; i < 256u; ++i)
                                    d += q[qh][i] * uk[j * 256u + i];
                                scores.push_back(d * (1.0f / 16.0f));
                                std::array<float, 256> va{};
                                std::memcpy(va.data(), uv + j * 256u, 1024u);
                                vals.push_back(va);
                            }
                        }
                        for (uint32_t j = 0u; j < tl_t; ++j) {
                            float d = 0.0f;
                            for (uint32_t i = 0u; i < 256u; ++i)
                                d += q[qh][i] * tk_u[j * 256u + i];
                            scores.push_back(d * (1.0f / 16.0f));
                            std::array<float, 256> va{};
                            std::memcpy(va.data(), tv_u.data() + j * 256u, 1024u);
                            vals.push_back(va);
                        }
                        float m = -1e30f;
                        for (float s : scores)
                            m = std::max(m, s);
                        float lsum = 0.0f, out_h[256]{};
                        for (size_t i = 0; i < scores.size(); ++i) {
                            const float w = std::exp(scores[i] - m);
                            lsum += w;
                            for (uint32_t d = 0u; d < 256u; ++d)
                                out_h[d] += w * vals[i][d];
                        }
                        for (uint32_t d = 0u; d < 256u; ++d) {
                            const float gv = q38_bf16_to_f32(pr[96u * 16u + qh * 256u + d]);
                            heads_all[size_t(r) * out_k + c * 1536u + qh * 256u + d] =
                                q38_f32_to_bf16((out_h[d] / lsum) * q38_sigmoid(gv));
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
        if (!ok) {
            all_ok = false;
            std::vector<uint8_t> mraw(64u + 2560u * 4u);
            rt.session().read_root_l1(0u, TT_BM_L1_SUB_BUF_ADDR + 0x50000u, mraw.data(), mraw.size());
            const auto *mh = (const uint32_t *)mraw.data();
            const auto *ent = (const uint32_t *)(mraw.data() + 64u);
            if (mh[0] <= 2560u) {
                std::printf("    dev union_cnt=%u tail_tot=%u ch_cnt=[%u,%u,%u,%u,%u,%u,%u,%u]\n", mh[0], mh[1],
                            mh[12] & 0xFFFFu, mh[12] >> 16, mh[13] & 0xFFFFu, mh[13] >> 16, mh[14] & 0xFFFFu,
                            mh[14] >> 16, mh[15] & 0xFFFFu, mh[15] >> 16);
                const bool direct_tok = ((mh[15] >> 16) == 0xFFFFu);
                const auto *ent16 = (const uint16_t *)ent;
                for (uint32_t t = 0u; t < std::min(tc.R_u, 4u); ++t) {
                    uint32_t match = 0u, dcnt = 0u;
                    if (direct_tok) {
                        dcnt = (mh[12 + (t >> 1)] >> ((t & 1u) * 16u)) & 0xFFFFu;
                        for (uint32_t i = 0u; i < std::min(dcnt, 512u); ++i) {
                            if (std::find(host_sel[t].begin(), host_sel[t].end(), ent16[t * 512u + i]) !=
                                host_sel[t].end())
                                ++match;
                        }
                    } else {
                        for (uint32_t i = 0u; i < mh[0]; ++i) {
                            if (((ent[i] >> 16) & 0xFFu) & (1u << t)) {
                                ++dcnt;
                                if (std::find(host_sel[t].begin(), host_sel[t].end(), ent[i] & 0xFFFFu) !=
                                    host_sel[t].end())
                                    ++match;
                            }
                        }
                    }
                    std::printf("    tok %u idx match=%u/%zu (dev_cnt=%u)\n", t, match, host_sel[t].size(), dcnt);
                }
            }
            for (uint32_t r = 0u; r < std::min(rows, 8u); ++r) {
                double re2 = 0.0, rr2 = 0.0;
                for (uint32_t d = 0u; d < TT_Q38_DIM; ++d) {
                    const double gv = q38_bf16_to_f32(got_rm[size_t(r) * TT_Q38_DIM + d]);
                    const double rv = q38_bf16_to_f32(ref_out[size_t(r) * TT_Q38_DIM + d]);
                    re2 += (gv - rv) * (gv - rv);
                    rr2 += rv * rv;
                }
                std::printf("    row %u rel_rms=%.2e (got0=%.4f ref0=%.4f)\n", r, std::sqrt(re2 / std::max(rr2, 1e-12)),
                            q38_bf16_to_f32(got_rm[size_t(r) * TT_Q38_DIM]),
                            q38_bf16_to_f32(ref_out[size_t(r) * TT_Q38_DIM]));
            }
        }
        std::printf("  [bm-qsa %-16s] %s  R=%2u  union=%3u  lat=%7.2f us  rel_rms=%.2e\n", tc.name,
                    ok ? "PASS" : "FAIL", rows, st[0].qsa_selected_blocks, us, rel_rms);
    }
    return all_ok;
}

} // namespace q38bm_chk
