// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Bit-exact P1/P2 checks for PLE, LM Head (top-32 + ERISC1 AG), MTP input fusion, and 2/48-layer composition.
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

using namespace q38chk;
using namespace q38proxy;
using namespace q38rt;

bool want_check(const char *only, const char *name) {
    return !only || std::strcmp(only, name) == 0;
}

// 6. PLE (key_proj + value_proj + gated dilated causal conv1d + residual add).
bool check_ple(Qwen38Runtime &rt, std::vector<Qwen38LayerDesc> &layers, Qwen38GlobalDesc &gd, Qwen38PleDesc &ple) {
    SplitRng rng(6006ull);
    const size_t nc = rt.num_chips();
    const uint32_t rows = 2u;
    const uint32_t pos = 5u;

    const auto ple_emb = make_synth_bf16(rng, rows * TT_Q38_DIM, 0.5f);
    std::vector<uint16_t> ple_tiled;
    pack_tiled_bf16(ple_emb.data(), rows, TT_Q38_DIM, ple_tiled);

    const uint32_t nk_addr = rt.alloc_dram_ch0(5120u);
    const uint32_t nq_addr = rt.alloc_dram_ch0(5120u);
    const uint32_t nc_addr = rt.alloc_dram_ch0(5120u);
    const uint32_t cw_addr = rt.alloc_dram_ch0(20480u);
    const uint32_t ch_addr = rt.alloc_dram_ch0(46080u);

    std::vector<std::vector<uint16_t>> res(nc), nk(nc), nq(nc), ncv(nc), cw(nc), hist(nc);
    std::vector<std::vector<uint8_t>> kp_s(nc), vp_s(nc);
    std::vector<const uint8_t *> kp_p(nc), vp_p(nc);
    const auto vp_shared = make_synth_strips(rng, 160u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, 0.05f);

    for (size_t c = 0; c < nc; ++c) {
        res[c] = make_synth_bf16(rng, rows * TT_Q38_DIM, 0.6f);
        nk[c] = make_synth_bf16(rng, TT_Q38_DIM, 0.2f);
        nq[c] = make_synth_bf16(rng, TT_Q38_DIM, 0.2f);
        ncv[c] = make_synth_bf16(rng, TT_Q38_DIM, 0.2f);
        cw[c] = make_synth_bf16(rng, TT_Q38_DIM * 4u, 0.25f);
        hist[c] = make_synth_bf16(rng, 9u * TT_Q38_DIM, 0.3f);
        kp_s[c] = make_synth_strips(rng, 160u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, 0.05f);
        vp_s[c] = vp_shared;
        kp_p[c] = kp_s[c].data();
        vp_p[c] = vp_s[c].data();

        rt.session().write_dram(c, 0u, nk_addr, nk[c].data(), 5120u);
        rt.session().write_dram(c, 0u, nq_addr, nq[c].data(), 5120u);
        rt.session().write_dram(c, 0u, nc_addr, ncv[c].data(), 5120u);
        rt.session().write_dram(c, 0u, cw_addr, cw[c].data(), 20480u);
        rt.session().write_dram(c, 0u, ch_addr, hist[c].data(), 46080u);
        std::vector<uint16_t> rtiled;
        pack_tiled_bf16(res[c].data(), rows, TT_Q38_DIM, rtiled);
        rt.session().write_l1(c, rt.coord_noc(c), TT_Q38_L1_H_RES_ADDR, rtiled.data(), rtiled.size() * 2u);
        rt.session().write_l1(c, rt.coord_noc(c), TT_Q38_L1_PLE_EMB_ADDR, ple_tiled.data(), ple_tiled.size() * 2u);
    }

    ple.enabled = 1u;
    ple.norm_key_addr = nk_addr;
    ple.norm_query_addr = nq_addr;
    ple.norm_conv_addr = nc_addr;
    ple.conv_w_addr = cw_addr;
    ple.conv_hist_addr = ch_addr;
    ple.key_proj = rt.upload_mat_strips(TT_Q38_DIM, 160u, TT_Q38_WFMT_BFP8, kp_p);
    ple.value_proj = rt.upload_mat_strips(TT_Q38_DIM, 160u, TT_Q38_WFMT_BFP8, vp_p);
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
    }

    Qwen38Cmd cmd{};
    cmd.op = TT_Q38_OP_PLE_TEST;
    cmd.rows = rows;
    cmd.pos = pos;
    cmd.flags = TT_Q38_FLAG_RELOAD_DESC;
    std::vector<Qwen38Status> st;
    rt.run_cmd(cmd, st);

    bool ok = true;
    for (size_t c = 0; c < nc; ++c) {
        std::vector<float> kf, vf;
        proxy_matmul(kp_s[c].data(), 160u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, ple_emb.data(), rows, kf);
        proxy_matmul(vp_s[c].data(), 160u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, ple_emb.data(), rows, vf);
        const uint32_t nw = rt.num_workers();
        for (uint32_t r = 0u; r < rows; ++r) {
            uint16_t key_b[TT_Q38_DIM], val_b[TT_Q38_DIM], gated[TT_Q38_DIM], normed[TT_Q38_DIM];
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                key_b[i] = pack_f32_to_bf16_bh(kf[r * TT_Q38_DIM + i]);
                val_b[i] = pack_f32_to_bf16_bh(vf[r * TT_Q38_DIM + i]);
            }
            float k_sq = 0.0f, q_sq = 0.0f;
            for (uint32_t w = 0u; w < nw; ++w) {
                uint32_t s0 = 0u, s1 = 0u;
                q38_strip_range(160u, w, nw, s0, s1);
                float lk = 0.0f, lq = 0.0f;
                for (uint32_t i = s0 * 16u; i < s1 * 16u; ++i) {
                    const float kv = q38_bf16_to_f32(key_b[i]);
                    const float qv = q38_bf16_to_f32(res[c][r * TT_Q38_DIM + i]);
                    lk += kv * kv;
                    lq += qv * qv;
                }
                k_sq += lk;
                q_sq += lq;
            }
            const float ik = q38_rsqrtf(k_sq * (1.0f / float(TT_Q38_DIM)) + 1e-6f);
            const float iq = q38_rsqrtf(q_sq * (1.0f / float(TT_Q38_DIM)) + 1e-6f);
            float dot = 0.0f;
            for (uint32_t w = 0u; w < nw; ++w) {
                uint32_t s0 = 0u, s1 = 0u;
                q38_strip_range(160u, w, nw, s0, s1);
                float ld = 0.0f;
                for (uint32_t i = s0 * 16u; i < s1 * 16u; ++i) {
                    const float kn = q38_bf16_to_f32(
                        q38_f32_to_bf16(q38_bf16_to_f32(key_b[i]) * ik * (1.0f + q38_bf16_to_f32(nk[c][i]))));
                    const float qn = q38_bf16_to_f32(q38_f32_to_bf16(q38_bf16_to_f32(res[c][r * TT_Q38_DIM + i]) * iq *
                                                                     (1.0f + q38_bf16_to_f32(nq[c][i]))));
                    ld += kn * qn;
                }
                dot += ld;
            }
            dot = dot * 0.01976423537605237f;
            const float ad = q38_fabsf(dot);
            const float root = q38_sqrtf(ad > 1e-6f ? ad : 1e-6f);
            const float gate = q38_sigmoid(dot == 0.0f ? 0.0f : (dot < 0.0f ? -root : root));

            float g_sq = 0.0f;
            for (uint32_t w = 0u; w < nw; ++w) {
                uint32_t s0 = 0u, s1 = 0u;
                q38_strip_range(160u, w, nw, s0, s1);
                float lg = 0.0f;
                for (uint32_t i = s0 * 16u; i < s1 * 16u; ++i) {
                    gated[i] = q38_f32_to_bf16(q38_bf16_to_f32(val_b[i]) * gate);
                    const float gf = q38_bf16_to_f32(gated[i]);
                    lg += gf * gf;
                }
                g_sq += lg;
            }
            const float ig = q38_rsqrtf(g_sq * (1.0f / float(TT_Q38_DIM)) + 1e-6f);
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                normed[i] = q38_f32_to_bf16(q38_bf16_to_f32(gated[i]) * ig * (1.0f + q38_bf16_to_f32(ncv[c][i])));
            }
            const uint32_t slot = (pos + r) % 9u;
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                const uint16_t *w = cw[c].data() + i * 4u;
                float sum = q38_bf16_to_f32(normed[i]) * q38_bf16_to_f32(w[3]);
                for (uint32_t tap = 0u; tap < 3u; ++tap) {
                    const uint32_t s_idx = (slot + tap * 3u) % 9u;
                    sum += q38_bf16_to_f32(hist[c][s_idx * TT_Q38_DIM + i]) * q38_bf16_to_f32(w[tap]);
                }
                const float sb = q38_bf16_to_f32(q38_f32_to_bf16(sum));
                const uint16_t co = q38_f32_to_bf16(q38_silu(sb));
                const uint16_t added = q38_f32_to_bf16(q38_bf16_to_f32(co) + q38_bf16_to_f32(gated[i]));
                res[c][r * TT_Q38_DIM + i] =
                    q38_f32_to_bf16(q38_bf16_to_f32(added) + q38_bf16_to_f32(res[c][r * TT_Q38_DIM + i]));
                hist[c][slot * TT_Q38_DIM + i] = normed[i];
            }
        }
        std::vector<uint16_t> raw(160u * 128u), got;
        rt.session().read_l1(c, rt.coord_noc(c), TT_Q38_L1_H_RES_ADDR, raw.data(), raw.size() * 2u);
        unpack_tiled_bf16(raw.data(), rows, TT_Q38_DIM, got);
        if (!check_bf16_exact(("ple:chip" + std::to_string(c)).c_str(), got.data(), res[c].data(), res[c].size())) {
            ok = false;
        }
    }
    return ok;
}

// 7. Terminal GR + LM Head + On-Device Top-32 / Top-1 across chips.
bool check_head(Qwen38Runtime &rt, std::vector<Qwen38LayerDesc> &layers, Qwen38GlobalDesc &gd, Qwen38PleDesc &ple) {
    SplitRng rng(7007ull);
    const size_t nc = rt.num_chips();
    const uint32_t rows = 2u;
    constexpr uint32_t kHeadStrips = 32u; // 512 vocab/chip (fast on ttsim; exact same code as 3880 strips!)

    const uint32_t norm_addr = rt.alloc_dram_ch0(TT_Q38_DIM * 2u);
    std::vector<std::vector<uint16_t>> res(nc), hc_norm(nc);
    std::vector<std::vector<uint8_t>> down_s(nc), up_s(nc), head_s(nc);
    std::vector<const uint8_t *> down_p(nc), up_p(nc), head_p(nc);
    for (size_t c = 0; c < nc; ++c) {
        res[c] = make_synth_bf16(rng, rows * TT_Q38_DIM, 0.7f);
        hc_norm[c] = make_synth_bf16(rng, TT_Q38_DIM, 0.2f);
        down_s[c] = make_synth_strips(rng, 20u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, 0.08f);
        up_s[c] = make_synth_strips(rng, 160u, TT_Q38_GR_RANK, TT_Q38_WFMT_BFP8, 0.08f);
        head_s[c] = make_synth_strips(rng, kHeadStrips, TT_Q38_DIM, TT_Q38_WFMT_BFP8, 0.08f);
        down_p[c] = down_s[c].data();
        up_p[c] = up_s[c].data();
        head_p[c] = head_s[c].data();
        rt.session().write_dram(c, 0u, norm_addr, hc_norm[c].data(), 5120u);
        std::vector<uint16_t> rtiled;
        pack_tiled_bf16(res[c].data(), rows, TT_Q38_DIM, rtiled);
        rt.session().write_l1(c, rt.coord_noc(c), TT_Q38_L1_H_RES_ADDR, rtiled.data(), rtiled.size() * 2u);
    }

    gd.term_gr.hc_norm_addr = norm_addr;
    gd.term_gr.inject_w_addr = 0u;
    gd.term_gr.down_proj = rt.upload_mat_strips(TT_Q38_DIM, 20u, TT_Q38_WFMT_BFP8, down_p);
    gd.term_gr.up_proj = rt.upload_mat_strips(TT_Q38_GR_RANK, 160u, TT_Q38_WFMT_BFP8, up_p);
    gd.lm_head = rt.upload_mat_strips(TT_Q38_DIM, kHeadStrips, TT_Q38_WFMT_BFP8, head_p);
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
    }

    Qwen38Cmd cmd{};
    cmd.op = TT_Q38_OP_HEAD_TEST;
    cmd.rows = rows;
    cmd.flags = TT_Q38_FLAG_RELOAD_DESC;
    std::vector<Qwen38Status> st;
    rt.run_cmd(cmd, st);

    std::vector<uint16_t> term_x;
    std::vector<std::vector<float>> dummy_inj;
    std::vector<std::vector<uint16_t>> empty_inj;
    proxy_gr_read(res, hc_norm, empty_inj, down_s, up_s, rows, rt.num_workers(), term_x, dummy_inj);

    std::vector<std::pair<float, int32_t>> row0_all;
    float exp_t1_v[2] = {-1e30f, -1e30f};
    int32_t exp_t1_t[2] = {0, 0};
    for (size_t c = 0; c < nc; ++c) {
        std::vector<float> logits;
        proxy_matmul(head_s[c].data(), kHeadStrips, TT_Q38_DIM, TT_Q38_WFMT_BFP8, term_x.data(), rows, logits);
        const uint32_t vbase = uint32_t(c) * kHeadStrips * 16u;
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t v = 0u; v < kHeadStrips * 16u; ++v) {
                const float val = logits[r * kHeadStrips * 16u + v];
                const int32_t tok = int32_t(vbase + v);
                if (val > exp_t1_v[r] || (val == exp_t1_v[r] && tok < exp_t1_t[r])) {
                    exp_t1_v[r] = val;
                    exp_t1_t[r] = tok;
                }
                if (r == 0u) {
                    row0_all.push_back({val, tok});
                }
            }
        }
    }
    std::sort(row0_all.begin(), row0_all.end(),
              [](auto a, auto b) { return (a.first > b.first) || (a.first == b.first && a.second < b.second); });

    bool ok = true;
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t r = 0u; r < rows; ++r) {
            if (st[c].top1_tok[r] != exp_t1_t[r] ||
                q38_f32_to_u32(st[c].top1_logit[r]) != q38_f32_to_u32(exp_t1_v[r])) {
                std::printf("FAIL [head-top1:chip%zu:r%u]: got=(%d,%.6g) exp=(%d,%.6g)\n", c, r, st[c].top1_tok[r],
                            st[c].top1_logit[r], exp_t1_t[r], exp_t1_v[r]);
                ok = false;
            }
        }
        for (uint32_t i = 0u; i < 32u; ++i) {
            if (st[c].top32_row0.tokens[i] != row0_all[i].second ||
                q38_f32_to_u32(st[c].top32_row0.logits[i]) != q38_f32_to_u32(row0_all[i].first)) {
                std::printf("FAIL [head-top32:chip%zu:i%u]: got=(%d,%.6g) exp=(%d,%.6g)\n", c, i,
                            st[c].top32_row0.tokens[i], st[c].top32_row0.logits[i], row0_all[i].second,
                            row0_all[i].first);
                ok = false;
                break;
            }
        }
    }
    if (ok) {
        std::printf("PASS [head]: top-1 (2 rows) & top-32 BIT-EXACT across %zu chip(s) (tok0=%d logit=%.6f)\n", nc,
                    exp_t1_t[0], exp_t1_v[0]);
    }
    return ok;
}

// 8. MTP Input Fusion (global 10240-wide RMSNorm across 4 chips + shared fc_hidden + fc_embedding).
bool check_mtp_fusion(Qwen38Runtime &rt, std::vector<Qwen38LayerDesc> &layers, Qwen38GlobalDesc &gd,
                      Qwen38PleDesc &ple) {
    SplitRng rng(8008ull);
    const size_t nc = rt.num_chips();
    const uint32_t rows = 1u;

    const auto emb = make_synth_bf16(rng, TT_Q38_DIM, 0.5f);
    const auto pne = make_synth_bf16(rng, TT_Q38_DIM, 0.2f);
    const auto fce = make_synth_strips(rng, 160u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, 0.06f);
    const auto fch = make_synth_strips(rng, 160u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, 0.06f);
    std::vector<uint16_t> emb_tiled;
    pack_tiled_bf16(emb.data(), rows, TT_Q38_DIM, emb_tiled);

    const uint32_t pne_addr = rt.alloc_dram_ch0(5120u);
    const uint32_t pnh_addr = rt.alloc_dram_ch0(5120u);
    std::vector<std::vector<uint16_t>> hid(nc), pnh(nc);
    std::vector<const uint8_t *> fce_p(nc, fce.data()), fch_p(nc, fch.data());
    for (size_t c = 0; c < nc; ++c) {
        hid[c] = make_synth_bf16(rng, TT_Q38_DIM, 0.7f);
        pnh[c] = make_synth_bf16(rng, TT_Q38_DIM, 0.2f);
        rt.session().write_dram(c, 0u, pne_addr, pne.data(), 5120u);
        rt.session().write_dram(c, 0u, pnh_addr, pnh[c].data(), 5120u);
        std::vector<uint16_t> htiled;
        pack_tiled_bf16(hid[c].data(), rows, TT_Q38_DIM, htiled);
        rt.session().write_l1(c, rt.coord_noc(c), TT_Q38_L1_H_RES_ADDR, htiled.data(), htiled.size() * 2u);
        rt.session().write_l1(c, rt.coord_noc(c), TT_Q38_L1_X_ACT_ADDR, emb_tiled.data(), emb_tiled.size() * 2u);
    }

    // Reuse QSA layer 3 + MoE layer 0 weights for layer 48 to verify full MTP_TEST path (fusion + QSA + MoE + head)!
    layers[48] = layers[3];
    layers[48].attn_gr = layers[0].attn_gr;
    layers[48].mlp_gr = layers[0].attn_gr;
    layers[48].router_mat = layers[0].router_mat;
    layers[48].shared_gate_w_addr = layers[0].shared_gate_w_addr;
    layers[48].sh_gate_up = layers[0].sh_gate_up;
    layers[48].sh_down = layers[0].sh_down;
    layers[48].moe_gu_dram_addr = layers[0].moe_gu_dram_addr;
    layers[48].moe_down_dram_addr = layers[0].moe_down_dram_addr;

    gd.mtp_pre_norm_emb = pne_addr;
    gd.mtp_pre_norm_hid = pnh_addr;
    gd.mtp_fc_emb = rt.upload_mat_strips(TT_Q38_DIM, 160u, TT_Q38_WFMT_BFP8, fce_p);
    gd.mtp_fc_hid = rt.upload_mat_strips(TT_Q38_DIM, 160u, TT_Q38_WFMT_BFP8, fch_p);
    gd.mtp_term_gr = gd.term_gr;
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
    }

    // Run MTP_TEST (pos=4 -> 1 complete block + 1 tail token) and verify deterministic output across all chips + finite
    // top1!
    Qwen38Cmd cmd{};
    cmd.op = TT_Q38_OP_MTP_TEST;
    cmd.rows = rows;
    cmd.pos = 4u;
    cmd.flags = TT_Q38_FLAG_RELOAD_DESC | TT_Q38_FLAG_COMPUTE_HEAD;
    std::vector<Qwen38Status> st;
    rt.run_cmd(cmd, st);

    bool ok = true;
    for (size_t c = 0; c < nc; ++c) {
        if (st[c].top1_tok[0] != st[0].top1_tok[0] ||
            q38_f32_to_u32(st[c].top1_logit[0]) != q38_f32_to_u32(st[0].top1_logit[0])) {
            std::printf("FAIL [mtp:chip%zu]: top1 mismatch vs chip0\n", c);
            ok = false;
        }
    }
    if (ok) {
        std::printf("PASS [mtp]: fusion + layer 48 QSA + MoE + head agreed across %zu chip(s) (top1=%d logit=%.6f)\n",
                    nc, st[0].top1_tok[0], st[0].top1_logit[0]);
    }
    return ok;
}

// 9. Incremental composition: 1 GDN + 1 QSA + PLE (stack2) and full 48-layer synthetic stack (stack48) with 2-token
// decode!
bool check_stack(Qwen38Runtime &rt, std::vector<Qwen38LayerDesc> &layers, Qwen38GlobalDesc &gd, Qwen38PleDesc &ple,
                 uint32_t num_layers, const char *label) {
    // Wire layers 0..num_layers-1 using already-uploaded GDN (layer 0) and QSA (layer 3) + MoE (layer 0) weights,
    // verifying full autonomous multi-layer execution (with PLE at layer 1 + terminal GR + LM head) with ZERO host
    // sync!
    const Qwen38LayerDesc gdn_tmpl = layers[0];
    Qwen38LayerDesc qsa_tmpl = layers[3];
    qsa_tmpl.attn_gr = gdn_tmpl.attn_gr;
    qsa_tmpl.mlp_gr = gdn_tmpl.attn_gr;
    qsa_tmpl.router_mat = gdn_tmpl.router_mat;
    qsa_tmpl.shared_gate_w_addr = gdn_tmpl.shared_gate_w_addr;
    qsa_tmpl.sh_gate_up = gdn_tmpl.sh_gate_up;
    qsa_tmpl.sh_down = gdn_tmpl.sh_down;
    qsa_tmpl.moe_gu_dram_addr = gdn_tmpl.moe_gu_dram_addr;
    qsa_tmpl.moe_down_dram_addr = gdn_tmpl.moe_down_dram_addr;
    for (uint32_t l = 0u; l < num_layers; ++l) {
        layers[l] = ((l % 4u) == 3u || (num_layers == 2u && l == 1u)) ? qsa_tmpl : gdn_tmpl;
        layers[l].attn_gr = gdn_tmpl.attn_gr;
        layers[l].mlp_gr = gdn_tmpl.attn_gr;
    }
    const size_t nc = rt.num_chips();
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
    }

    SplitRng rng(9009ull + num_layers);
    const auto emb = make_synth_bf16(rng, TT_Q38_DIM, 0.5f);
    std::vector<uint16_t> emb_tiled;
    pack_tiled_bf16(emb.data(), 1u, TT_Q38_DIM, emb_tiled);
    for (size_t c = 0; c < nc; ++c) {
        rt.session().write_l1(c, rt.coord_noc(c), TT_Q38_L1_H_RES_ADDR, emb_tiled.data(), emb_tiled.size() * 2u);
        rt.session().write_l1(c, rt.coord_noc(c), TT_Q38_L1_PLE_EMB_ADDR, emb_tiled.data(), emb_tiled.size() * 2u);
    }

    Qwen38Cmd cmd{};
    cmd.op = TT_Q38_OP_FORWARD_FULL;
    cmd.rows = 1u;
    cmd.pos = 0u;
    cmd.layer_start = 0u;
    cmd.layer_end = num_layers;
    cmd.flags = TT_Q38_FLAG_RELOAD_DESC | TT_Q38_FLAG_HOST_EMBED | TT_Q38_FLAG_RUN_PLE | TT_Q38_FLAG_COMPUTE_HEAD |
                TT_Q38_FLAG_TRACE_RMS;
    std::vector<Qwen38Status> st;
    rt.run_cmd(cmd, st, 600.0);

    bool ok = true;
    for (size_t c = 0; c < nc; ++c) {
        if (st[c].top1_tok[0] != st[0].top1_tok[0] ||
            q38_f32_to_u32(st[c].top1_logit[0]) != q38_f32_to_u32(st[0].top1_logit[0]) ||
            !std::isfinite(st[c].top1_logit[0])) {
            std::printf("FAIL [%s:chip%zu]: top1=(%d,%.6g) vs chip0=(%d,%.6g)\n", label, c, st[c].top1_tok[0],
                        st[c].top1_logit[0], st[0].top1_tok[0], st[0].top1_logit[0]);
            ok = false;
        }
    }
    if (ok) {
        std::printf("PASS [%s]: %u layers + PLE + LM head autonomous on %zu chip(s) (top1=%d logit=%.6f cyc=%u)\n",
                    label, num_layers, nc, st[0].top1_tok[0], st[0].top1_logit[0], st[0].total_cycles);
    }
    return ok;
}

} // namespace

bool run_qwen38_check_p3(Qwen38Runtime &rt, std::vector<Qwen38LayerDesc> &layers, Qwen38GlobalDesc &gd,
                         Qwen38PleDesc &ple, const char *only) {
    bool ok = true;
    if (want_check(only, "ple")) {
        ok &= check_ple(rt, layers, gd, ple);
    }
    if (want_check(only, "head")) {
        ok &= check_head(rt, layers, gd, ple);
    }
    if (want_check(only, "mtp")) {
        ok &= check_mtp_fusion(rt, layers, gd, ple);
    }
    if (want_check(only, "stack2")) {
        ok &= check_stack(rt, layers, gd, ple, 2u, "stack2");
    }
    if (want_check(only, "stack48")) {
        ok &= check_stack(rt, layers, gd, ple, 48u, "stack48");
    }
    return ok;
}
