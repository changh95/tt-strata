// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full real-weight TTQ uploaders (PLE, LM Head, Embeddings, GDN, QSA, MoE) for Track 1 `brisc_qwen38_decode`.
// Reuses existing `~/weights/qwen38-flash-next/model-bfp4e-bfp8d-mtp.ttq` with zero extra disk
// and supports load-time --router-fmt bf16|bfp8|bfp4 and --shexp-fmt bfp8|bfp4!
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "qwen38_dec_weights_moe.h"
#include "qwen38_expert_slots_host.h"

namespace q38dec_wt {

inline DecPleDesc upload_dec_ple_raw(q38dec_rt::Qwen38DecRuntime &rt, const uint16_t *nk, const uint16_t *nq,
                                     const uint16_t *ncv, const uint16_t *cw, const uint8_t *kp, const uint8_t *vp) {
    const size_t nc = rt.num_chips();
    DecPleDesc ple{};
    ple.enabled = 1u;
    ple.norm_key_addr = rt.alloc_dram_all_ch(5120u);
    ple.norm_query_addr = rt.alloc_dram_all_ch(5120u);
    ple.norm_conv_addr = rt.alloc_dram_all_ch(5120u);
    ple.conv_w_addr = rt.alloc_dram_all_ch(20480u);
    for (uint32_t s = 0u; s < 4u; ++s) {
        // Transpose conv1d.weight [2560, 4] -> [4, 2560] BF16 for 32-wide SFPU PLE!
        std::vector<uint16_t> cw_t(4u * TT_Q38_DIM);
        const uint16_t *cs = cw + s * TT_Q38_DIM * 4u;
        for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
            for (uint32_t tp = 0u; tp < 4u; ++tp) {
                cw_t[tp * TT_Q38_DIM + i] = cs[i * 4u + tp];
            }
        }
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_dram(c, s, ple.norm_key_addr, nk + s * TT_Q38_DIM, 5120u);
            rt.session().write_dram(c, s, ple.norm_query_addr, nq + s * TT_Q38_DIM, 5120u);
            rt.session().write_dram(c, s, ple.norm_conv_addr, ncv + s * TT_Q38_DIM, 5120u);
            rt.session().write_dram(c, s, ple.conv_w_addr, cw_t.data(), 20480u);
        }
    }
    constexpr uint32_t kSb = TT_Q38_DIM * 17u;
    const uint32_t ks = 640u / uint32_t(nc);
    const uint32_t vs = 160u / uint32_t(nc);
    const uint32_t kp_ch = (ks + 7u) / 8u;
    const uint32_t vp_ch = (vs + 7u) / 8u;
    ple.key_proj_addr = rt.alloc_dram_all_ch(kp_ch * kSb);
    ple.val_proj_addr = rt.alloc_dram_all_ch(vp_ch * kSb);
    std::vector<uint8_t> kbuf(kp_ch * kSb, 0u), vbuf(vp_ch * kSb, 0u);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(kbuf.begin(), kbuf.end(), 0u);
            for (uint32_t s = ch; s < ks; s += 8u) {
                std::memcpy(kbuf.data() + size_t(s >> 3) * kSb, kp + (c * ks + s) * kSb, kSb);
            }
            rt.session().write_dram(c, ch, ple.key_proj_addr, kbuf.data(), kbuf.size());

            std::fill(vbuf.begin(), vbuf.end(), 0u);
            for (uint32_t s = ch; s < vs; s += 8u) {
                std::memcpy(vbuf.data() + size_t(s >> 3) * kSb, vp + (c * vs + s) * kSb, kSb);
            }
            rt.session().write_dram(c, ch, ple.val_proj_addr, vbuf.data(), vbuf.size());
        }
    }
    return ple;
}

inline void upload_dec_lm_head_raw(q38dec_rt::Qwen38DecRuntime &rt, const uint8_t *head_bfp8, uint32_t strips_per_chip,
                                   DecGlobalDesc &gd) {
    const size_t nc = rt.num_chips();
    constexpr uint32_t kSb = TT_Q38_DIM * 17u;
    const uint32_t per_ch = (strips_per_chip + 7u) / 8u;
    gd.lm_head_strips = strips_per_chip;
    gd.lm_head_addr = rt.alloc_dram_all_ch(per_ch * kSb);
    std::vector<uint8_t> buf(per_ch * kSb, 0u);
    for (size_t c = 0; c < nc; ++c) {
        const uint8_t *chip_base = head_bfp8 + c * strips_per_chip * kSb;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(buf.begin(), buf.end(), 0u);
            for (uint32_t s = ch; s < strips_per_chip; s += 8u) {
                std::memcpy(buf.data() + size_t(s >> 3) * kSb, chip_base + size_t(s) * kSb, kSb);
            }
            rt.session().write_dram(c, ch, gd.lm_head_addr, buf.data(), buf.size());
        }
    }
    const uint32_t mask_ch_b = (((strips_per_chip + 7u) / 8u + 31u) & ~31u) * 2u;
    gd.gen_mask_dram_addr = rt.alloc_dram_all_ch(mask_ch_b);
    gd.ctx_mask_dram_addr = rt.alloc_dram_all_ch(mask_ch_b);
    gd.grammar_mask_dram_addr = rt.alloc_dram_all_ch(mask_ch_b);
    std::vector<uint8_t> zmask(mask_ch_b, 0u);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            rt.session().write_dram(c, ch, gd.gen_mask_dram_addr, zmask.data(), zmask.size());
            rt.session().write_dram(c, ch, gd.ctx_mask_dram_addr, zmask.data(), zmask.size());
            rt.session().write_dram(c, ch, gd.grammar_mask_dram_addr, zmask.data(), zmask.size());
        }
    }
}

inline void upload_dec_gdn(q38dec_rt::Qwen38DecRuntime &rt, const TtqFile &ttq, const std::string &prefix,
                           DecLayerDesc &ld) {
    const size_t nc = rt.num_chips();
    constexpr uint32_t kSb = TT_Q38_DIM * 17u;
    const auto *qkv_base = (const uint8_t *)ttq.data(ttq.require(prefix + "linear_attn.in_proj_qkv.weight"));
    const auto *z_base = (const uint8_t *)ttq.data(ttq.require(prefix + "linear_attn.in_proj_z.weight"));
    const auto *a_base = (const uint8_t *)ttq.data(ttq.require(prefix + "linear_attn.in_proj_a.weight"));
    const auto *b_base = (const uint8_t *)ttq.data(ttq.require(prefix + "linear_attn.in_proj_b.weight"));
    const auto *o_base = (const uint8_t *)ttq.data(ttq.require(prefix + "linear_attn.out_proj.weight"));
    const auto &ral = ttq.require(prefix + "linear_attn.A_log");
    const auto &rdb = ttq.require(prefix + "linear_attn.dt_bias");
    const auto &rnw = ttq.require(prefix + "linear_attn.norm.weight");
    const auto *cw_full = (const uint16_t *)ttq.data(ttq.require(prefix + "linear_attn.conv1d.weight"));

    std::vector<std::vector<uint8_t>> proj_c(nc, std::vector<uint8_t>(258u * kSb));
    std::vector<const uint8_t *> proj_p(nc);
    std::vector<std::vector<uint16_t>> cw_c(nc, std::vector<uint16_t>(TT_Q38_GDN_QKV_DIM * 4u));
    std::vector<const uint16_t *> cw_p(nc);
    std::vector<std::vector<uint8_t>> p0_c(nc, std::vector<uint8_t>(384u, 0u));
    std::vector<const uint8_t *> p0_p(nc);
    std::vector<float> blk_a(16u * TT_Q38_DIM), blk_b(16u * TT_Q38_DIM);
    uint16_t nw_bf16[128]{};
    q38wt::read_ttq_bf16_slice(ttq, rnw, 0u, 128u, nw_bf16);

    for (size_t c = 0; c < nc; ++c) {
        std::memcpy(proj_c[c].data() + 0u * kSb, qkv_base + (c * 32u) * kSb, 32u * kSb);
        std::memcpy(proj_c[c].data() + 32u * kSb, qkv_base + (128u + c * 32u) * kSb, 32u * kSb);
        std::memcpy(proj_c[c].data() + 64u * kSb, qkv_base + (256u + c * 96u) * kSb, 96u * kSb);
        std::memcpy(proj_c[c].data() + 160u * kSb, z_base + c * 96u * kSb, 96u * kSb);
        std::fill(blk_a.begin(), blk_a.end(), 0.0f);
        std::fill(blk_b.begin(), blk_b.end(), 0.0f);
        for (uint32_t vh = 0u; vh < 12u; ++vh) {
            const uint32_t gvh = uint32_t(c) * 12u + vh;
            q38wt::unpack_bfp8_strip_row(a_base + (gvh / 16u) * kSb, TT_Q38_DIM, gvh % 16u,
                                         blk_a.data() + vh * TT_Q38_DIM);
            q38wt::unpack_bfp8_strip_row(b_base + (gvh / 16u) * kSb, TT_Q38_DIM, gvh % 16u,
                                         blk_b.data() + vh * TT_Q38_DIM);
        }
        pack_bfp8_qstrip(blk_a.data(), TT_Q38_DIM, proj_c[c].data() + 256u * kSb);
        pack_bfp8_qstrip(blk_b.data(), TT_Q38_DIM, proj_c[c].data() + 257u * kSb);
        proj_p[c] = proj_c[c].data();

        std::memcpy(cw_c[c].data() + 0u * 4u, cw_full + (c * 512u) * 4u, 512u * 8u);
        std::memcpy(cw_c[c].data() + 512u * 4u, cw_full + (2048u + c * 512u) * 4u, 512u * 8u);
        std::memcpy(cw_c[c].data() + 1024u * 4u, cw_full + (4096u + c * 1536u) * 4u, 1536u * 8u);
        cw_p[c] = cw_c[c].data();

        float al_f[12], db_f[12];
        q38wt::read_ttq_f32_slice(ttq, ral, c * 12u, 12u, al_f);
        q38wt::read_ttq_f32_slice(ttq, rdb, c * 12u, 12u, db_f);
        std::memcpy(p0_c[c].data(), al_f, 48u);
        std::memcpy(p0_c[c].data() + 48u, db_f, 48u);
        std::memcpy(p0_c[c].data() + 96u, nw_bf16, 256u);
        p0_p[c] = p0_c[c].data();
    }
    upload_dec_gdn_raw(rt, proj_p, o_base, cw_p, p0_p, ld);
}

inline void upload_dec_qsa(q38dec_rt::Qwen38DecRuntime &rt, const TtqFile &ttq, const std::string &prefix,
                           uint32_t max_seq_len, bool kv_bfp4, DecLayerDesc &ld) {
    const size_t nc = rt.num_chips();
    constexpr uint32_t kSb = TT_Q38_DIM * 17u;
    const auto *q_base = (const uint8_t *)ttq.data(ttq.require(prefix + "self_attn.q_proj.weight"));
    const auto *k_base = (const uint8_t *)ttq.data(ttq.require(prefix + "self_attn.k_proj.weight"));
    const auto *v_base = (const uint8_t *)ttq.data(ttq.require(prefix + "self_attn.v_proj.weight"));
    const auto *iqk_base = (const uint8_t *)ttq.data(ttq.require(prefix + "self_attn.indexer.index_qk_proj.weight"));
    const auto *o_base = (const uint8_t *)ttq.data(ttq.require(prefix + "self_attn.o_proj.weight"));

    std::vector<std::vector<uint8_t>> proj_c(nc, std::vector<uint8_t>(264u * kSb));
    std::vector<const uint8_t *> proj_p(nc);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t lh = 0u; lh < 6u; ++lh) {
            const uint32_t gh = uint32_t(c) * 6u + lh;
            std::memcpy(proj_c[c].data() + (0u + lh * 16u) * kSb, q_base + (gh * 32u + 0u) * kSb, 16u * kSb);
            std::memcpy(proj_c[c].data() + (96u + lh * 16u) * kSb, q_base + (gh * 32u + 16u) * kSb, 16u * kSb);
        }
        const uint32_t kvh = (c < 2u) ? 0u : 1u;
        std::memcpy(proj_c[c].data() + 192u * kSb, k_base + kvh * 16u * kSb, 16u * kSb);
        std::memcpy(proj_c[c].data() + 208u * kSb, v_base + kvh * 16u * kSb, 16u * kSb);
        std::memcpy(proj_c[c].data() + 224u * kSb, iqk_base, 40u * kSb);
        proj_p[c] = proj_c[c].data();
    }
    uint8_t p0[1536]{};
    std::memcpy(p0, ttq.data(ttq.require(prefix + "self_attn.q_norm.weight")), 512u);
    std::memcpy(p0 + 512u, ttq.data(ttq.require(prefix + "self_attn.k_norm.weight")), 512u);
    std::memcpy(p0 + 1024u, ttq.data(ttq.require(prefix + "self_attn.indexer.q_layernorm.weight")), 256u);
    std::memcpy(p0 + 1280u, ttq.data(ttq.require(prefix + "self_attn.indexer.k_layernorm.weight")), 256u);
    upload_dec_qsa_raw(rt, proj_p, o_base, p0, max_seq_len, kv_bfp4, ld);
}

inline void upload_dec_moe(q38dec_rt::Qwen38DecRuntime &rt, const TtqFile &ttq, const std::string &prefix,
                           uint32_t router_wfmt, uint32_t sh_wfmt, DecLayerDesc &ld) {
    q38slots::require_identity_experts("upload_dec_moe (Track 1)", ld.moe_slot_tab_addr);
    const auto *gw = (const uint16_t *)ttq.data(ttq.require(prefix + "mlp.gate.weight"));
    const auto *sgw = (const uint16_t *)ttq.data(ttq.require(prefix + "mlp.shared_expert_gate.weight"));
    const auto *rsg = (const uint8_t *)ttq.data(ttq.require(prefix + "mlp.shared_expert.gate_proj.weight"));
    const auto *rsu = (const uint8_t *)ttq.data(ttq.require(prefix + "mlp.shared_expert.up_proj.weight"));
    const auto *rsd = (const uint8_t *)ttq.data(ttq.require(prefix + "mlp.shared_expert.down_proj.weight"));
    const auto *egu = (const uint8_t *)ttq.data(ttq.require(prefix + "mlp.experts.gate_up_proj"));
    const auto *edn = (const uint8_t *)ttq.data(ttq.require(prefix + "mlp.experts.down_proj"));
    const uint32_t n_exp = uint32_t(ttq.require(prefix + "mlp.gate.weight").shape[0]);
    upload_dec_moe_raw(rt, gw, sgw, rsg, rsu, rsd, egu, edn, router_wfmt, sh_wfmt, ld, n_exp, n_exp,
                       ttq_header_top_k(ttq.header()));
}

inline DecPleDesc upload_dec_ple(q38dec_rt::Qwen38DecRuntime &rt, const TtqFile &ttq) {
    const std::string p = "model.language_model.layers.1.ple.";
    const auto *nk = (const uint16_t *)ttq.data(ttq.require(p + "norm_key.weight"));
    const auto *nq = (const uint16_t *)ttq.data(ttq.require(p + "norm_query.weight"));
    const auto *ncv = (const uint16_t *)ttq.data(ttq.require(p + "norm_conv.weight"));
    const auto *cw = (const uint16_t *)ttq.data(ttq.require(p + "conv1d.weight"));
    const auto *kp = (const uint8_t *)ttq.data(ttq.require(p + "key_proj.weight"));
    const auto *vp = (const uint8_t *)ttq.data(ttq.require(p + "value_proj.weight"));
    return upload_dec_ple_raw(rt, nk, nq, ncv, cw, kp, vp);
}

inline void upload_dec_global(q38dec_rt::Qwen38DecRuntime &rt, const TtqFile &ttq, uint32_t max_seq_len,
                              DecGlobalDesc &gd) {
    const size_t nc = rt.num_chips();
    gd.max_seq_len = max_seq_len;
    // Embeddings striped by tok & 7 across all 8 DRAM channels:
    const auto *emb = (const uint8_t *)ttq.data(ttq.require("model.language_model.embed_tokens.weight"));
    constexpr uint32_t kRowB = TT_Q38_DIM * 2u;
    constexpr uint32_t kRowsCh = TT_Q38_VOCAB / 8u;
    gd.embed_dram_addr = rt.alloc_dram_all_ch(kRowsCh * kRowB);
    std::vector<uint8_t> ebuf(size_t(kRowsCh) * kRowB);
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        for (uint32_t i = 0u; i < kRowsCh; ++i) {
            std::memcpy(ebuf.data() + size_t(i) * kRowB, emb + size_t(i * 8u + ch) * kRowB, kRowB);
        }
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_dram(c, ch, gd.embed_dram_addr, ebuf.data(), ebuf.size());
        }
    }

    // RoPE table on DRAM ch 0:
    std::vector<float> rope(size_t(max_seq_len) * 64u, 0.0f);
    for (uint32_t p = 0u; p < max_seq_len; ++p) {
        for (uint32_t i = 0u; i < 32u; ++i) {
            const double ang = double(p) / std::pow(1e7, double(2u * i) / 64.0);
            rope[size_t(p) * 64u + i] = float(std::cos(ang));
            rope[size_t(p) * 64u + 32u + i] = float(std::sin(ang));
        }
    }
    gd.rope_addr = rt.alloc_dram_ch0(uint32_t(rope.size() * sizeof(float)));
    for (size_t c = 0; c < nc; ++c) {
        rt.session().write_dram(c, 0u, gd.rope_addr, rope.data(), rope.size() * sizeof(float));
    }

    // Terminal GR (no inject) + 248,320 LM head (3880 strips/chip):
    gd.term_gr = upload_dec_gr(rt, ttq, "model.language_model.hyper_connection_mixer.", false);
    const auto *hb = (const uint8_t *)ttq.data(ttq.require("lm_head.weight"));
    upload_dec_lm_head_raw(rt, hb, TT_Q38_VOCAB_PER_CHIP / 16u, gd);
}

} // namespace q38dec_wt
