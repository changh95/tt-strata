// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Step 2c QSA sparse gate check at pos=4098 (1024 blocks -> top-512 + 3-tok tail, BFP8 direct UNPACR!).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "qwen38_dec_fw.h"
#include "qwen38_dec_rt.h"
#include "qwen38_dec_weights.h"
#include "qwen38_math.h"
#include "qwen38_proxy.h"
#include "requant.h"

namespace q38dec_chk {

struct QsaLcg {
    uint64_t s = 0x517CC1B727220A95ull;
    uint32_t next_u32() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return uint32_t(s >> 32);
    }
    float next_f32() {
        return (float(int32_t(next_u32()) >> 8) / 8388608.0f) * 0.5f;
    }
};

inline void host_norm_rope(float *v, const uint16_t *nw, uint32_t dim, const float *rope_cs) {
    float sq = 0.0f;
    for (uint32_t d = 0u; d < dim; ++d) {
        sq += v[d] * v[d];
    }
    const float ir = q38_rsqrtf(sq / float(dim) + 1e-6f);
    for (uint32_t d = 0u; d < dim; ++d) {
        v[d] = q38_bf16_to_f32(q38_f32_to_bf16(v[d] * ir * (1.0f + q38_bf16_to_f32(nw[d]))));
    }
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float c = rope_cs[i], s = rope_cs[32u + i];
        const float x0 = v[i], x1 = v[i + 32u];
        v[i] = x0 * c - x1 * s;
        v[i + 32u] = x1 * c + x0 * s;
    }
}

inline bool check_qsa4096(q38dec_rt::Qwen38DecRuntime &rt) {
    const size_t nc = rt.num_chips();
    QsaLcg rng;
    constexpr uint32_t kPos = 4098u; // 1024 complete blocks + 3-tok tail -> forces top-512 sparse selection!
    constexpr uint32_t kNumBlks = 1024u;
    constexpr uint32_t kMaxSeq = 4224u;
    constexpr uint32_t kProjSb = TT_Q38_DIM * 17u;
    const uint32_t out_k = uint32_t(nc) * TT_Q38_QSA_Q_DIM;

    std::vector<std::vector<uint8_t>> proj_c(nc, std::vector<uint8_t>(264u * kProjSb));
    std::vector<const uint8_t *> proj_p(nc);
    std::vector<float> ftmp(16u * TT_Q38_DIM);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t s = 0u; s < 264u; ++s) {
            for (float &v : ftmp) {
                v = rng.next_f32() * 0.1f;
            }
            pack_bfp8_qstrip(ftmp.data(), TT_Q38_DIM, proj_c[c].data() + size_t(s) * kProjSb);
        }
        proj_p[c] = proj_c[c].data();
    }
    std::vector<uint8_t> out_bfp8(160u * out_k * 17u);
    std::vector<float> oftmp(16u * out_k);
    for (uint32_t s = 0u; s < 160u; ++s) {
        for (float &v : oftmp) {
            v = rng.next_f32() * 0.1f;
        }
        pack_bfp8_qstrip(oftmp.data(), out_k, out_bfp8.data() + size_t(s) * out_k * 17u);
    }

    uint16_t p0_w[768];
    for (uint32_t i = 0u; i < 768u; ++i) {
        p0_w[i] = q38_f32_to_bf16(rng.next_f32() * 0.25f);
    }
    std::vector<float> rope(size_t(kMaxSeq) * 64u, 0.0f);
    for (uint32_t p = 0u; p < kMaxSeq; ++p) {
        for (uint32_t i = 0u; i < 32u; ++i) {
            const double ang = double(p) / std::pow(1e7, double(2u * i) / 64.0);
            rope[size_t(p) * 64u + i] = float(std::cos(ang));
            rope[size_t(p) * 64u + 32u + i] = float(std::sin(ang));
        }
    }

    std::vector<DecLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(DecLayerDesc));
    DecGlobalDesc gd{};
    DecPleDesc ple{};
    gd.max_seq_len = kMaxSeq;
    gd.rope_addr = rt.alloc_dram_ch0(uint32_t(rope.size() * sizeof(float)));
    for (size_t c = 0; c < nc; ++c) {
        rt.session().write_dram(c, 0u, gd.rope_addr, rope.data(), rope.size() * sizeof(float));
    }
    layers[0].is_qsa = 1u;
    q38dec_wt::upload_dec_qsa_raw(rt, proj_p, out_bfp8.data(), (const uint8_t *)p0_w, kMaxSeq, false, layers[0]);

    // Populate 1024 complete BFP8 KV blocks + 16-blk BF16 idx_k strips + 2-tok pre-existing tail!
    std::vector<uint8_t> kv_all(size_t(kNumBlks) * TT_Q38_KV_BFP8_BLK_BYTES);
    std::vector<uint16_t> idx_k_all(size_t(kNumBlks) * 128u);
    std::vector<float> kv_f(4u * 256u);
    for (uint32_t b = 0u; b < kNumBlks; ++b) {
        for (float &v : kv_f) {
            v = rng.next_f32() * 0.4f;
        }
        q38_pack_kv4_bfp8_half(kv_f.data(), kv_all.data() + size_t(b) * TT_Q38_KV_BFP8_BLK_BYTES);
        for (float &v : kv_f) {
            v = rng.next_f32() * 0.4f;
        }
        q38_pack_kv4_bfp8_half(kv_f.data(), kv_all.data() + size_t(b) * TT_Q38_KV_BFP8_BLK_BYTES + 1088u);
        for (uint32_t d = 0u; d < 128u; ++d) {
            idx_k_all[b * 128u + d] = q38_f32_to_bf16(rng.next_f32() * (1.0f + 0.002f * float(b & 31u)));
        }
    }
    const uint32_t blks_per_ch = (((kNumBlks + 7u) / 8u) + 15u) & ~15u;
    const uint32_t ng_per_ch = blks_per_ch / 16u;
    std::vector<uint8_t> kv_ch(blks_per_ch * TT_Q38_KV_BFP8_BLK_BYTES, 0u);
    std::vector<uint8_t> ik_ch(ng_per_ch * 4096u, 0u);
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        std::fill(kv_ch.begin(), kv_ch.end(), 0u);
        std::fill(ik_ch.begin(), ik_ch.end(), 0u);
        for (uint32_t lb = 0u; lb * 8u + ch < kNumBlks; ++lb) {
            const uint32_t b = lb * 8u + ch;
            std::memcpy(kv_ch.data() + size_t(lb) * TT_Q38_KV_BFP8_BLK_BYTES,
                        kv_all.data() + size_t(b) * TT_Q38_KV_BFP8_BLK_BYTES, TT_Q38_KV_BFP8_BLK_BYTES);
        }
        for (uint32_t g = 0u; g < ng_per_ch; ++g) {
            uint16_t rows16[16u * 128u]{};
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint32_t b = (g * 16u + r) * 8u + ch;
                if (b < kNumBlks) {
                    std::memcpy(rows16 + r * 128u, idx_k_all.data() + b * 128u, 256u);
                }
            }
            pack_bf16_tensix_rows(rows16, 128u, ik_ch.data() + size_t(g) * 4096u);
        }
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_dram(c, ch, layers[0].state_addr, kv_ch.data(), kv_ch.size());
            rt.session().write_dram(c, ch, layers[0].idx_k_addr, ik_ch.data(), ik_ch.size());
        }
    }

    std::vector<float> tail_init(10240u / 4u, 0.0f);
    for (uint32_t t = 0u; t < 2u; ++t) {
        for (uint32_t d = 0u; d < 256u; ++d) {
            tail_init[t * 256u + d] = rng.next_f32() * 0.4f;
            tail_init[1024u + t * 256u + d] = rng.next_f32() * 0.4f;
        }
        for (uint32_t d = 0u; d < 128u; ++d) {
            tail_init[2048u + t * 128u + d] = rng.next_f32() * 0.4f;
        }
    }
    std::vector<uint16_t> x_in(TT_Q38_DIM);
    for (auto &v : x_in) {
        v = q38_f32_to_bf16(rng.next_f32());
    }
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
        rt.session().write_dram(c, 0u, layers[0].aux_state_addr, tail_init.data(), 10240u);
        rt.session().write_root_l1(c, TT_DEC_L1_X_ACT_ADDR, x_in.data(), x_in.size() * sizeof(uint16_t));
    }

    // Host reference for pos=4098:
    std::vector<uint8_t> in_ref0(kNumBlks, 0u);
    std::vector<uint16_t> gated_all(out_k, 0u);
    for (size_t c = 0; c < nc; ++c) {
        std::vector<uint16_t> pr(264u * 16u);
        for (uint32_t s = 0u; s < 264u; ++s) {
            float pf[16]{};
            q38proxy::proxy_mvmul_strip(proj_c[c].data() + size_t(s) * kProjSb, TT_Q38_DIM, TT_Q38_WFMT_BFP8,
                                        x_in.data(), 1u, pf, true);
            for (uint32_t l = 0u; l < 16u; ++l) {
                pr[s * 16u + l] = q38proxy::pack_f32_to_bf16_bh(pf[l]);
            }
        }
        float q[6][256], iq[4][128], tk[3][256], tv[3][256];
        for (uint32_t h = 0u; h < 6u; ++h) {
            for (uint32_t d = 0u; d < 256u; ++d) {
                q[h][d] = q38_bf16_to_f32(pr[h * 256u + d]);
            }
            host_norm_rope(q[h], p0_w, 256u, rope.data() + size_t(kPos) * 64u);
        }
        for (uint32_t h = 0u; h < 4u; ++h) {
            for (uint32_t d = 0u; d < 128u; ++d) {
                iq[h][d] = q38_bf16_to_f32(pr[224u * 16u + h * 128u + d]);
            }
            host_norm_rope(iq[h], p0_w + 512u, 128u, rope.data() + size_t(kPos) * 64u);
        }
        for (uint32_t t = 0u; t < 2u; ++t) {
            std::memcpy(tk[t], tail_init.data() + t * 256u, 1024u);
            std::memcpy(tv[t], tail_init.data() + 1024u + t * 256u, 1024u);
        }
        for (uint32_t d = 0u; d < 256u; ++d) {
            tk[2][d] = q38_bf16_to_f32(pr[192u * 16u + d]);
            tv[2][d] = q38_bf16_to_f32(pr[208u * 16u + d]);
        }
        host_norm_rope(tk[2], p0_w + 256u, 256u, rope.data() + size_t(kPos) * 64u);

        std::vector<std::pair<float, uint32_t>> sc(kNumBlks);
        std::vector<uint16_t> iq_bf16(4u * 128u);
        for (uint32_t h = 0u; h < 4u; ++h) {
            for (uint32_t d = 0u; d < 128u; ++d) {
                iq_bf16[h * 128u + d] = q38_f32_to_bf16(iq[h][d]);
            }
        }
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            for (uint32_t g = 0u; g < ng_per_ch; ++g) {
                uint16_t rows16[16u * 128u]{};
                for (uint32_t r = 0u; r < 16u; ++r) {
                    const uint32_t b = (g * 16u + r) * 8u + ch;
                    if (b < kNumBlks) {
                        std::memcpy(rows16 + r * 128u, idx_k_all.data() + b * 128u, 256u);
                    }
                }
                uint8_t strip[4096];
                pack_bf16_tensix_rows(rows16, 128u, strip);
                float y4[4u * 16u]{};
                q38proxy::proxy_mvmul_strip(strip, 128u, TT_Q38_WFMT_BF16, iq_bf16.data(), 4u, y4, false);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    const uint32_t b = (g * 16u + r) * 8u + ch;
                    if (b >= kNumBlks) {
                        continue;
                    }
                    float tot = 0.0f;
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        if (y4[h * 16u + r] > 0.0f) {
                            tot += y4[h * 16u + r];
                        }
                    }
                    sc[b] = {tot * 0.08838834764831845f, b};
                }
            }
        }
        std::nth_element(sc.begin(), sc.begin() + 512, sc.end(), [](auto a, auto b) {
            return (a.first > b.first) || (a.first == b.first && a.second < b.second);
        });
        if (c == 0u) {
            for (uint32_t i = 0u; i < 512u; ++i) {
                in_ref0[sc[i].second] = 1u;
            }
        }
        for (uint32_t h = 0u; h < 6u; ++h) {
            float m = -1e30f, l = 0.0f, o[256]{};
            auto add_tok = [&](const float *k, const float *v) {
                float dot = 0.0f;
                for (uint32_t d = 0u; d < 256u; ++d) {
                    dot += q[h][d] * k[d];
                }
                const float s = dot * 0.0625f;
                if (l == 0.0f) {
                    m = s;
                    l = 1.0f;
                    std::memcpy(o, v, 1024u);
                } else if (s > m) {
                    const float e = std::exp(m - s);
                    m = s;
                    l = l * e + 1.0f;
                    for (uint32_t d = 0u; d < 256u; ++d) {
                        o[d] = o[d] * e + v[d];
                    }
                } else {
                    const float w = std::exp(s - m);
                    l += w;
                    for (uint32_t d = 0u; d < 256u; ++d) {
                        o[d] += w * v[d];
                    }
                }
            };
            float ku[1024], vu[1024];
            for (uint32_t i = 0u; i < 512u; ++i) {
                const uint32_t b = sc[i].second;
                q38_unpack_kv4_bfp8_half(kv_all.data() + size_t(b) * 2176u, ku);
                q38_unpack_kv4_bfp8_half(kv_all.data() + size_t(b) * 2176u + 1088u, vu);
                for (uint32_t t = 0u; t < 4u; ++t) {
                    add_tok(ku + t * 256u, vu + t * 256u);
                }
            }
            for (uint32_t t = 0u; t < 3u; ++t) {
                add_tok(tk[t], tv[t]);
            }
            for (uint32_t d = 0u; d < 256u; ++d) {
                gated_all[c * 1536u + h * 256u + d] =
                    q38_f32_to_bf16((o[d] / l) * q38_sigmoid(q38_bf16_to_f32(pr[96u * 16u + h * 256u + d])));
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
    cmd.op = TT_DEC_OP_QSA_TEST;
    cmd.pos = kPos;
    cmd.layer_start = 0u;
    cmd.flags = TT_DEC_FLAG_RELOAD_DESC;
    std::vector<DecStatus> st;
    rt.run_cmd(cmd, st, 60.0);

    uint32_t max_cyc = 0u;
    bool sel_ok = true;
    float max_diff = 0.0f;
    double sq_err = 0.0, sq_ref = 0.0;
    std::vector<uint16_t> got(TT_Q38_DIM);
    for (size_t c = 0; c < nc; ++c) {
        max_cyc = std::max(max_cyc, st[c].total_cycles);
        if (st[c].qsa_selected_blocks != 512u) {
            sel_ok = false;
        }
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
    uint16_t dev_sel[512]{};
    constexpr uint32_t kSelBlocksOff = 16u + 6u * 1024u + 4u * 1024u + 4u * 1024u;
    rt.session().read_root_l1(0u, TT_DEC_L1_QSA_PKT_ADDR + kSelBlocksOff, dev_sel, sizeof(dev_sel));
    uint32_t sel_match = 0u;
    for (uint32_t i = 0u; i < 512u; ++i) {
        if (dev_sel[i] < kNumBlks && in_ref0[dev_sel[i]]) {
            ++sel_match;
        }
    }
    const double rel_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
    const double ref_rms = std::sqrt(sq_ref / double(nc * TT_Q38_DIM));
    const bool ok = sel_ok && (rel_rms < 5e-3);
    std::printf("  [dec-qsa   pos=4098 BFP8-UNPACR] %s  %.2f us/QSA sel=%u (match=%u/512) rel_rms=%.2e (ref_rms=%.2e) "
                "max_diff=%.2e\n",
                ok ? "PASS" : "FAIL", double(max_cyc) / 1350.0, st[0].qsa_selected_blocks, sel_match, rel_rms, ref_rms,
                max_diff);

    // Second check: pos=4099 (slot==3) with use_l1_tail=true -> exercises async_slot3 KV + idx_k pack on 112-helper
    // silicon (verifying ikn_w isolation from r_heads AND DRAM write completion before run_qsa_step returns!).
    std::vector<uint8_t> tail_4098(10240u, 0u);
    std::vector<float> tail0_f(10240u / 4u, 0.0f);
    for (size_t c = 0; c < nc; ++c) {
        rt.session().read_dram(c, 0u, layers[0].aux_state_addr, tail_4098.data(), 10240u);
        if (c == 0u) {
            std::memcpy(tail0_f.data(), tail_4098.data(), 10240u);
        }
        rt.session().write_root_l1(c, TT_DEC_L1_EXTRA_ADDR + 0x10000u, tail_4098.data(), 10240u);
        rt.session().write_root_l1(c, TT_DEC_L1_X_ACT_ADDR, x_in.data(), x_in.size() * sizeof(uint16_t));
    }
    DecCmd cmd3{};
    cmd3.op = TT_DEC_OP_QSA_TEST;
    cmd3.pos = kPos + 1u; // 4099 -> slot==3, blk=1024 (ch=0, lb=128, g=8, row=0)
    cmd3.arg0 = 1u;       // use_l1_tail=true -> triggers dec_qsa_async_pack_slot3 on silicon!
    cmd3.layer_start = 0u;
    cmd3.flags = 0u;
    std::vector<DecStatus> st3;
    rt.run_cmd(cmd3, st3, 60.0);

    // Host reference for chip 0's newly packed block 1024 (K, V, and idx_k):
    std::vector<uint16_t> pr0(264u * 16u);
    for (uint32_t s = 0u; s < 264u; ++s) {
        float pf[16]{};
        q38proxy::proxy_mvmul_strip(proj_c[0].data() + size_t(s) * kProjSb, TT_Q38_DIM, TT_Q38_WFMT_BFP8, x_in.data(),
                                    1u, pf, true);
        for (uint32_t l = 0u; l < 16u; ++l) {
            pr0[s * 16u + l] = q38proxy::pack_f32_to_bf16_bh(pf[l]);
        }
    }
    float k3[256], v3[256];
    for (uint32_t d = 0u; d < 256u; ++d) {
        k3[d] = q38_bf16_to_f32(pr0[192u * 16u + d]);
        v3[d] = q38_bf16_to_f32(pr0[208u * 16u + d]);
    }
    host_norm_rope(k3, p0_w + 256u, 256u, rope.data() + size_t(kPos + 1u) * 64u);
    std::memcpy(tail0_f.data() + 3u * 256u, k3, 1024u);
    std::memcpy(tail0_f.data() + 1024u + 3u * 256u, v3, 1024u);
    for (uint32_t d = 0u; d < 128u; ++d) {
        tail0_f[2048u + 3u * 128u + d] = q38_bf16_to_f32(pr0[256u * 16u + d]);
    }
    uint8_t kv_ref[TT_Q38_KV_BFP8_BLK_BYTES]{};
    q38_pack_kv4_bfp8_half(tail0_f.data(), kv_ref);
    q38_pack_kv4_bfp8_half(tail0_f.data() + 1024u, kv_ref + 1088u);
    float ik_ref[128]{};
    for (uint32_t d = 0u; d < 128u; ++d) {
        ik_ref[d] = 0.25f * (tail0_f[2048u + d] + tail0_f[2048u + 128u + d] + tail0_f[2048u + 256u + d] +
                             tail0_f[2048u + 384u + d]);
    }
    host_norm_rope(ik_ref, p0_w + 640u, 128u, rope.data() + size_t(1024u * 4u) * 64u);

    uint8_t kv_got[TT_Q38_KV_BFP8_BLK_BYTES]{};
    uint8_t ik_strip_got[4096]{};
    rt.session().read_dram(0u, 0u, layers[0].state_addr + 128u * TT_Q38_KV_BFP8_BLK_BYTES, kv_got, sizeof(kv_got));
    rt.session().read_dram(0u, 0u, layers[0].idx_k_addr + 8u * 4096u, ik_strip_got, sizeof(ik_strip_got));

    float k_ref_u[1024], v_ref_u[1024], k_got_u[1024], v_got_u[1024];
    q38_unpack_kv4_bfp8_half(kv_ref, k_ref_u);
    q38_unpack_kv4_bfp8_half(kv_ref + 1088u, v_ref_u);
    q38_unpack_kv4_bfp8_half(kv_got, k_got_u);
    q38_unpack_kv4_bfp8_half(kv_got + 1088u, v_got_u);
    float kv_max = 0.0f;
    for (uint32_t i = 0u; i < 1024u; ++i) {
        kv_max = std::max(kv_max, std::fabs(k_got_u[i] - k_ref_u[i]));
        kv_max = std::max(kv_max, std::fabs(v_got_u[i] - v_ref_u[i]));
    }
    float ik_max = 0.0f;
    // tt-strata Q-L (2026-12-14): the strip is transposed, as pack_bf16_tensix_rows writes it and every track reads it: block row r,
    // element kt * 16 + c sits at tile kt, index c * 16 + r. This check used to read row r as 16 contiguous values (tile[c]), which
    // for r = 0 compares element 0 and then 15 zeros: queue306-310's "ik_max 2.55" on every build, the original included.
    constexpr uint32_t kRow = (1024u >> 3) & 15u; // block 1024: lb 128, group 8, row 0
    for (uint32_t kt = 0u; kt < 8u; ++kt) {
        const auto *tile = (const uint16_t *)(ik_strip_got + kt * 512u);
        for (uint32_t c = 0u; c < 16u; ++c) {
            const float g = q38_bf16_to_f32(tile[c * 16u + kRow]);
            const float r = q38_bf16_to_f32(q38_f32_to_bf16(ik_ref[kt * 16u + c]));
            ik_max = std::max(ik_max, std::fabs(g - r));
        }
    }
    uint32_t max_cyc3 = 0u;
    for (size_t c = 0; c < nc; ++c) {
        max_cyc3 = std::max(max_cyc3, st3[c].total_cycles);
    }
    const bool ok3 = (st3[0].qsa_selected_blocks == 512u) && (kv_max < 5e-3f) && (ik_max < 5e-3f);
    std::printf("  [dec-qsa   pos=4099 async-slot3] %s  %.2f us/QSA sel=%u kv_max=%.2e ik_max=%.2e\n",
                ok3 ? "PASS" : "FAIL", double(max_cyc3) / 1350.0, st3[0].qsa_selected_blocks, kv_max, ik_max);
    return ok && ok3;
}

} // namespace q38dec_chk
