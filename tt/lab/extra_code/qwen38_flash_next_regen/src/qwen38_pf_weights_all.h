// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Single-Copy MoE / PLE / Global / MTP TTQ Uploaders + Track 1 & Track 2 Descriptor Sync (`src/qwen38_pf_weights_all.h`):
// - Uploads ONE single copy of the 17.0 GB/chip BFP4 routed experts, embeddings, LM head, RoPE, and states!
// - Populates `Pf*Desc` AND optionally Track 1 `Dec*Desc` / Track 2 `Bm*Desc` pointing to the EXACT SAME GDDR6 addresses!
#pragma once

#include "qwen38_bm_weights_ttq.h"
#include "qwen38_dec_weights_ttq.h"
#include "qwen38_pf_weights.h"

namespace q38pf_wt {

// Upload MoE layer: 64-row router + sh_gu + sh_dn (dense ~0.5 MB/L!) + SINGLE-COPY BFP4 routed experts (`moe_gu`+`moe_dn`)!
inline void upload_pf_moe(q38pf_rt::Qwen38PfRuntime &rt, const TtqFile &ttq, const std::string &prefix,
                          uint32_t router_wfmt, uint32_t sh_wfmt, PfLayerDesc &ld, bool alloc_routed = true,
                          bool use_t2_moe_layout = false) {
    q38slots::require_identity_experts(use_t2_moe_layout ? "upload_pf_moe (the pf-run tool's Track 2 copy)"
                                                         : "upload_pf_moe (Track 1)",
                                       ld.moe_slot_tab_addr);
    const size_t nc = rt.num_chips();
    const auto *gw = (const uint16_t *)ttq.data(ttq.require(prefix + "mlp.gate.weight"));
    const auto *sgw = (const uint16_t *)ttq.data(ttq.require(prefix + "mlp.shared_expert_gate.weight"));
    const auto *rsg = (const uint8_t *)ttq.data(ttq.require(prefix + "mlp.shared_expert.gate_proj.weight"));
    const auto *rsu = (const uint8_t *)ttq.data(ttq.require(prefix + "mlp.shared_expert.up_proj.weight"));
    const auto *rsd = (const uint8_t *)ttq.data(ttq.require(prefix + "mlp.shared_expert.down_proj.weight"));
    // Q-L B1b: E from the router's rows, K from the .ttq header (ld.moe_ek = E | K << 16).
    const uint32_t n_exp = uint32_t(ttq.require(prefix + "mlp.gate.weight").shape[0]);
    const uint32_t top_k = ttq_header_top_k(ttq.header());
    if (!q38_moe_ek_valid(n_exp, top_k)) throw std::runtime_error("upload_pf_moe: " + prefix + ": bad expert count / top-k");
    ld.moe_ek = q38_pack_moe_ek(n_exp, top_k);

    // 1. Router + shared_gate (rtr_s = E/16 + 1 strips -> E/64 + 1 N-blocks BFP8, K=2560, sf=16; 33 -> 9 at E = 512)!
    const uint32_t n_exp_s = n_exp >> 4, rtr_s = n_exp_s + 1u, rtr_nb = (n_exp >> 6) + 1u;
    std::vector<uint8_t> r33_pk(size_t(rtr_s) * TT_Q38_DIM * 17u);
    std::vector<const uint8_t *> r33_p(rtr_nb * 4u, nullptr);
    std::vector<float> frow(16u * TT_Q38_DIM);
    for (uint32_t s = 0u; s < rtr_s; ++s) {
        std::fill(frow.begin(), frow.end(), 0.0f);
        const uint32_t nr = (s < n_exp_s) ? 16u : 1u;
        for (uint32_t r = 0u; r < nr; ++r) {
            const uint16_t *src = (s < n_exp_s) ? (gw + size_t(s * 16u + r) * TT_Q38_DIM) : sgw;
            for (uint32_t k = 0u; k < TT_Q38_DIM; ++k)
                frow[r * TT_Q38_DIM + k] = q38_bf16_to_f32(src[k]);
        }
        pack_bfp8_qstrip(frow.data(), TT_Q38_DIM, r33_pk.data() + size_t(s) * TT_Q38_DIM * 17u);
        r33_p[s] = r33_pk.data() + size_t(s) * TT_Q38_DIM * 17u;
    }
    ld.router_wfmt = TT_MM_FMT_BFP8;
    ld.router_mm_addr = upload_mm64_replicated(rt, r33_p, TT_Q38_DIM, 16u, TT_MM_FMT_BFP8);
    (void)router_wfmt;

    // 2. Shared expert gate+up (20 strips/chip -> 5 N-blocks, K=2560, sf=16) & down (40/160 strips/chip -> 10/40 N-blocks, sf=10)!
    const bool sh_bfp4 = (sh_wfmt == TT_Q38_WFMT_BFP4);
    const uint32_t sh_mm_fmt = sh_bfp4 ? TT_MM_FMT_BFP4 : TT_MM_FMT_BFP8;
    const uint32_t gu_sb = sh_bfp4 ? (TT_Q38_DIM * 9u) : (TT_Q38_DIM * 17u);
    std::vector<uint8_t> sgu_g4, sgu_u4, sdn_4;
    if (sh_bfp4) {
        q38dec_wt::requant_bfp8_to_bfp4(rsg, uint32_t(nc) * 10u, TT_Q38_DIM, sgu_g4);
        q38dec_wt::requant_bfp8_to_bfp4(rsu, uint32_t(nc) * 10u, TT_Q38_DIM, sgu_u4);
    }
    const uint8_t *sg_s = sh_bfp4 ? sgu_g4.data() : rsg;
    const uint8_t *su_s = sh_bfp4 ? sgu_u4.data() : rsu;
    std::vector<std::vector<const uint8_t *>> sh_gu_p(nc, std::vector<const uint8_t *>(20u));
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t s = 0u; s < 10u; ++s) {
            sh_gu_p[c][s] = sg_s + size_t(c * 10u + s) * gu_sb;
            sh_gu_p[c][10u + s] = su_s + size_t(c * 10u + s) * gu_sb;
        }
    }
    ld.sh_wfmt = sh_mm_fmt;
    ld.sh_gu_mm_addr = upload_mm64_from_strips(rt, sh_gu_p, TT_Q38_DIM, 16u, sh_mm_fmt, 0u);

    const uint32_t blocks = 160u / uint32_t(nc), dn_k = uint32_t(nc) * TT_Q38_MOE_INTER_CHIP;
    const uint32_t dn_sb = sh_bfp4 ? (dn_k * 9u) : (dn_k * 17u);
    if (sh_bfp4) {
        q38dec_wt::requant_bfp8_to_bfp4(rsd, 160u, dn_k, sdn_4);
    }
    const uint8_t *sd_s = sh_bfp4 ? sdn_4.data() : rsd;
    std::vector<std::vector<const uint8_t *>> sh_dn_p(nc, std::vector<const uint8_t *>(blocks));
    for (size_t c = 0; c < nc; ++c)
        for (uint32_t b = 0u; b < blocks; ++b)
            sh_dn_p[c][b] = sd_s + size_t(c * blocks + b) * dn_sb;
    ld.sh_dn_mm_addr = upload_mm64_from_strips(rt, sh_dn_p, dn_k, 10u, sh_mm_fmt, 0u);

    // 3. SINGLE-COPY BFP4 routed experts: Track 1 bijective full pairs (`use_t2_moe_layout=false`) OR Track 2 exact
    //    `s=8,9` half-K (`use_t2_moe_layout=true`, `ld.moe_gu_half_addr != 0u`) — BOTH read by Track 3 with ZERO dup!
    if (alloc_routed) {
        const auto *egu = (const uint8_t *)ttq.data(ttq.require(prefix + "mlp.experts.gate_up_proj"));
        const auto *edn = (const uint8_t *)ttq.data(ttq.require(prefix + "mlp.experts.down_proj"));
        constexpr uint32_t kGuSb = TT_Q38_DIM * 9u, kGuHalfSb = kGuSb / 2u, kPairBytes = 2u * kGuSb;
        const uint32_t blk_per_ch = (blocks + 7u) / 8u;
        const uint32_t dn_raw = dn_k * 9u, dn_sb4 = q38pf_rt::align64(dn_raw);
        ld.moe_dn_dram_addr = rt.alloc_dram_all_ch(n_exp * blk_per_ch * dn_sb4);

        const uint32_t src_e_strips = uint32_t(nc) * 20u, src_half = uint32_t(nc) * 10u;
        std::vector<uint8_t> dn_ch(n_exp * blk_per_ch * dn_sb4, 0u);
        if (!use_t2_moe_layout) {
            const uint32_t pairs_per_ch = ((n_exp + 7u) / 8u) * 10u;
            ld.moe_gu_dram_addr = rt.alloc_dram_all_ch(pairs_per_ch * kPairBytes);
            ld.moe_gu_half_addr = 0u;
            std::vector<uint8_t> gu_ch(pairs_per_ch * kPairBytes, 0u);
            for (size_t c = 0; c < nc; ++c) {
                const uint32_t blk0 = uint32_t(c) * blocks;
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    std::fill(gu_ch.begin(), gu_ch.end(), 0u);
                    for (uint32_t e = 0u; e < n_exp; ++e) {
                        const uint32_t r = e & 7u, s0 = (ch - r * 3u) & 7u, base_slot = (e >> 3) * 10u;
                        auto store_pair = [&](uint32_t s, uint32_t slot) {
                            uint8_t *dst = gu_ch.data() + size_t(slot) * kPairBytes;
                            std::memcpy(dst, egu + (size_t(e) * src_e_strips + c * 10u + s) * kGuSb, kGuSb);
                            std::memcpy(dst + kGuSb, egu + (size_t(e) * src_e_strips + src_half + c * 10u + s) * kGuSb,
                                        kGuSb);
                        };
                        store_pair(s0, base_slot + r);
                        if (s0 == 0u) store_pair(8u, base_slot + 8u);
                        else if (s0 == 1u) store_pair(9u, base_slot + 9u);
                    }
                    rt.session().write_dram(c, ch, ld.moe_gu_dram_addr, gu_ch.data(), gu_ch.size());

                    std::fill(dn_ch.begin(), dn_ch.end(), 0u);
                    for (uint32_t e = 0u; e < n_exp; ++e)
                        for (uint32_t b = ch; b < blocks; b += 8u)
                            std::memcpy(dn_ch.data() + (size_t(e) * blk_per_ch + (b >> 3)) * dn_sb4,
                                        edn + (size_t(e) * 160u + blk0 + b) * dn_raw, dn_raw);
                    rt.session().write_dram(c, ch, ld.moe_dn_dram_addr, dn_ch.data(), dn_ch.size());
                }
            }
        } else {
            const uint32_t gu_full_bytes = n_exp * kPairBytes;
            const uint32_t gu_ch_bytes = gu_full_bytes + n_exp * kGuHalfSb;
            ld.moe_gu_dram_addr = rt.alloc_dram_all_ch(gu_ch_bytes);
            ld.moe_gu_half_addr = ld.moe_gu_dram_addr + gu_full_bytes;
            std::vector<uint8_t> gu_ch(gu_ch_bytes, 0u);
            for (size_t c = 0; c < nc; ++c) {
                const uint32_t blk0 = uint32_t(c) * blocks;
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    std::fill(gu_ch.begin(), gu_ch.end(), 0u);
                    const uint32_t s_h = 8u + (ch >> 2), up_off = (ch & 2u) ? src_half : 0u;
                    for (uint32_t e = 0u; e < n_exp; ++e) {
                        uint8_t *dst = gu_ch.data() + size_t(e) * kPairBytes;
                        std::memcpy(dst, egu + (size_t(e) * src_e_strips + c * 10u + ch) * kGuSb, kGuSb);
                        std::memcpy(dst + kGuSb, egu + (size_t(e) * src_e_strips + src_half + c * 10u + ch) * kGuSb,
                                    kGuSb);
                        const uint8_t *hsrc = egu + (size_t(e) * src_e_strips + up_off + c * 10u + s_h) * kGuSb;
                        uint8_t *hdst = gu_ch.data() + gu_full_bytes + size_t(e) * kGuHalfSb;
                        if ((ch & 1u) == 0u) {
                            std::memcpy(hdst, hsrc, 1280u);
                            std::memcpy(hdst + 1280u, hsrc + 2048u, 10240u);
                        } else {
                            std::memcpy(hdst, hsrc + 1280u, 768u);
                            std::memcpy(hdst + 768u, hsrc + 18432u, 512u);
                            std::memcpy(hdst + 1280u, hsrc + 2048u + 10240u, 6144u);
                            std::memcpy(hdst + 1280u + 6144u, hsrc + 18432u + 512u, 4096u);
                        }
                    }
                    rt.session().write_dram(c, ch, ld.moe_gu_dram_addr, gu_ch.data(), gu_ch.size());

                    std::fill(dn_ch.begin(), dn_ch.end(), 0u);
                    for (uint32_t e = 0u; e < n_exp; ++e)
                        for (uint32_t b = ch; b < blocks; b += 8u)
                            std::memcpy(dn_ch.data() + (size_t(e) * blk_per_ch + (b >> 3)) * dn_sb4,
                                        edn + (size_t(e) * 160u + blk0 + b) * dn_raw, dn_raw);
                    rt.session().write_dram(c, ch, ld.moe_dn_dram_addr, dn_ch.data(), dn_ch.size());
                }
            }
        }
    }
}

inline PfPleDesc upload_pf_ple(q38pf_rt::Qwen38PfRuntime &rt, const TtqFile &ttq, const PfPleDesc *reuse = nullptr) {
    const size_t nc = rt.num_chips();
    const std::string p = "model.language_model.layers.1.ple.";
    const auto *nk = (const uint16_t *)ttq.data(ttq.require(p + "norm_key.weight"));
    const auto *nq = (const uint16_t *)ttq.data(ttq.require(p + "norm_query.weight"));
    const auto *ncv = (const uint16_t *)ttq.data(ttq.require(p + "norm_conv.weight"));
    const auto *cw = (const uint16_t *)ttq.data(ttq.require(p + "conv1d.weight"));
    const auto *kp = (const uint8_t *)ttq.data(ttq.require(p + "key_proj.weight"));
    const auto *vp = (const uint8_t *)ttq.data(ttq.require(p + "value_proj.weight"));

    PfPleDesc ple{};
    ple.enabled = 1u;
    if (reuse) {
        ple.norm_key_addr = reuse->norm_key_addr;
        ple.norm_query_addr = reuse->norm_query_addr;
        ple.norm_conv_addr = reuse->norm_conv_addr;
        ple.conv_w_addr = reuse->conv_w_addr;
        ple.conv_hist_addr = reuse->conv_hist_addr;
    } else {
        ple.norm_key_addr = rt.alloc_dram_all_ch(5120u);
        ple.norm_query_addr = rt.alloc_dram_all_ch(5120u);
        ple.norm_conv_addr = rt.alloc_dram_all_ch(5120u);
        ple.conv_w_addr = rt.alloc_dram_all_ch(20480u);
        ple.conv_hist_addr = rt.alloc_dram_all_ch(46080u);
        std::vector<uint8_t> zh(46080u, 0u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            std::vector<uint16_t> cw_t(4u * TT_Q38_DIM);
            const uint16_t *cs = cw + s * TT_Q38_DIM * 4u;
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i)
                for (uint32_t tp = 0u; tp < 4u; ++tp)
                    cw_t[tp * TT_Q38_DIM + i] = cs[i * 4u + tp];
            for (size_t c = 0; c < nc; ++c) {
                rt.session().write_dram(c, s, ple.norm_key_addr, nk + s * TT_Q38_DIM, 5120u);
                rt.session().write_dram(c, s, ple.norm_query_addr, nq + s * TT_Q38_DIM, 5120u);
                rt.session().write_dram(c, s, ple.norm_conv_addr, ncv + s * TT_Q38_DIM, 5120u);
                rt.session().write_dram(c, s, ple.conv_w_addr, cw_t.data(), 20480u);
                rt.session().write_dram(c, s, ple.conv_hist_addr, zh.data(), zh.size());
            }
        }
    }
    constexpr uint32_t kSb = TT_Q38_DIM * 17u;
    std::vector<const uint8_t *> ks(640u), vs(160u);
    for (uint32_t s = 0u; s < 640u; ++s) ks[s] = kp + size_t(s) * kSb;
    for (uint32_t s = 0u; s < 160u; ++s) vs[s] = vp + size_t(s) * kSb;
    ple.key_mm_addr = upload_mm64_replicated(rt, ks, TT_Q38_DIM, 16u, TT_MM_FMT_BFP8);
    ple.val_mm_addr = upload_mm64_replicated(rt, vs, TT_Q38_DIM, 16u, TT_MM_FMT_BFP8);
    return ple;
}

inline void upload_pf_global_and_mtp(q38pf_rt::Qwen38PfRuntime &rt, const TtqFile &ttq, uint32_t max_seq_len,
                                     bool load_mtp, PfGlobalDesc &gd, PfLayerDesc &mtp_ld,
                                     const PfGlobalDesc *reuse_shared = nullptr) {
    const size_t nc = rt.num_chips();
    gd.max_seq_len = max_seq_len;
    if (reuse_shared) {
        gd.embed_dram_addr = reuse_shared->embed_dram_addr;
        gd.rope_addr = reuse_shared->rope_addr;
        gd.lm_head_addr = reuse_shared->lm_head_addr;
        gd.lm_head_strips = reuse_shared->lm_head_strips;
    } else {
        const auto *emb = (const uint8_t *)ttq.data(ttq.require("model.language_model.embed_tokens.weight"));
        constexpr uint32_t kRowB = TT_Q38_DIM * 2u, kRowsCh = TT_Q38_VOCAB / 8u;
        gd.embed_dram_addr = rt.alloc_dram_all_ch(kRowsCh * kRowB);
        std::vector<uint8_t> ebuf(size_t(kRowsCh) * kRowB);
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            for (uint32_t i = 0u; i < kRowsCh; ++i)
                std::memcpy(ebuf.data() + size_t(i) * kRowB, emb + size_t(i * 8u + ch) * kRowB, kRowB);
            for (size_t c = 0; c < nc; ++c)
                rt.session().write_dram(c, ch, gd.embed_dram_addr, ebuf.data(), ebuf.size());
        }
        std::vector<float> rope(size_t(max_seq_len) * 64u, 0.0f);
        for (uint32_t p = 0u; p < max_seq_len; ++p)
            for (uint32_t i = 0u; i < 32u; ++i) {
                const double ang = double(p) / std::pow(1e7, double(2u * i) / 64.0);
                rope[size_t(p) * 64u + i] = float(std::cos(ang));
                rope[size_t(p) * 64u + 32u + i] = float(std::sin(ang));
            }
        gd.rope_addr = rt.alloc_dram_ch0(uint32_t(rope.size() * 4u));
        for (size_t c = 0; c < nc; ++c)
            rt.session().write_dram(c, 0u, gd.rope_addr, rope.data(), rope.size() * 4u);

        constexpr uint32_t kSb = TT_Q38_DIM * 17u;
        const uint32_t spc = (TT_Q38_VOCAB / uint32_t(nc)) / 16u;
        const uint32_t per_ch = (spc + 7u) / 8u;
        gd.lm_head_strips = spc;
        gd.lm_head_addr = rt.alloc_dram_all_ch(per_ch * kSb);
        const auto *hb = (const uint8_t *)ttq.data(ttq.require("lm_head.weight"));
        std::vector<uint8_t> hbuf(per_ch * kSb, 0u);
        for (size_t c = 0; c < nc; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                std::fill(hbuf.begin(), hbuf.end(), 0u);
                for (uint32_t s = ch; s < spc; s += 8u)
                    std::memcpy(hbuf.data() + size_t(s >> 3) * kSb, hb + (c * spc + s) * kSb, kSb);
                rt.session().write_dram(c, ch, gd.lm_head_addr, hbuf.data(), hbuf.size());
            }
        }
    }
    gd.handoff_hres_addr = rt.alloc_dram_all_ch(TT_Q38_DIM * 4u);
    gd.term_gr = upload_pf_gr(rt, ttq, "model.language_model.hyper_connection_mixer.", false,
                              reuse_shared ? reuse_shared->term_gr.hc_norm_addr : 0u);
    if (load_mtp) {
        gd.mtp_pre_norm_emb = rt.alloc_dram_ch0(5120u);
        gd.mtp_pre_norm_hid = rt.alloc_dram_all_ch(5120u);
        const auto *pne = (const uint16_t *)ttq.data(ttq.require("mtp.pre_fc_norm_embedding.weight"));
        const auto *pnh = (const uint16_t *)ttq.data(ttq.require("mtp.pre_fc_norm_hidden.weight"));
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_dram(c, 0u, gd.mtp_pre_norm_emb, pne, 5120u);
            for (uint32_t s = 0u; s < 4u; ++s)
                rt.session().write_dram(c, s, gd.mtp_pre_norm_hid, pnh + s * TT_Q38_DIM, 5120u);
        }
        constexpr uint32_t kSb = TT_Q38_DIM * 17u;
        const auto *fe = (const uint8_t *)ttq.data(ttq.require("mtp.fc_embedding.weight"));
        const auto *fh = (const uint8_t *)ttq.data(ttq.require("mtp.fc_hidden.weight"));
        std::vector<const uint8_t *> fep(160u), fhp(160u);
        for (uint32_t s = 0u; s < 160u; ++s) {
            fep[s] = fe + size_t(s) * kSb;
            fhp[s] = fh + size_t(s) * kSb;
        }
        gd.mtp_fc_emb_mm = upload_mm64_replicated(rt, fep, TT_Q38_DIM, 16u, TT_MM_FMT_BFP8);
        gd.mtp_fc_hid_mm = upload_mm64_replicated(rt, fhp, TT_Q38_DIM, 16u, TT_MM_FMT_BFP8);
        mtp_ld.attn_gr = upload_pf_gr(rt, ttq, "mtp.layers.0.attn_hyper_connection.", true);
        upload_pf_qsa(rt, ttq, "mtp.layers.0.", max_seq_len, mtp_ld, !reuse_shared, true);
    }
}

inline PfScratchDesc alloc_pf_scratch(q38pf_rt::Qwen38PfRuntime &rt, uint32_t max_chunk) {
    const uint32_t nc = uint32_t(rt.num_chips());
    const uint32_t m_blocks = max_chunk >> 6, t_loc = max_chunk / nc, sm = t_loc >> 6;
    const uint32_t ch_slots = (sm + 7u) >> 3, m_per_ch = (m_blocks + 7u) >> 3;
    PfScratchDesc sc{};
    sc.tokens_dram_addr = rt.alloc_dram_ch0((max_chunk + 16u) * 4u);
    sc.ple_emb_addr = rt.alloc_dram_all_ch(ch_slots * 40u * 8192u);
    sc.hres_addr = rt.alloc_dram_all_ch(ch_slots * 160u * 8192u); // BF16 face-tiled H_res (matches Track 1/2!)
    sc.norm_res_addr = rt.alloc_dram_all_ch(ch_slots * 160u * 8192u);
    sc.gr_ctrl_addr = rt.alloc_dram_all_ch(std::max(0x180000u, ch_slots * 40u * 8192u));
    sc.gr_up_addr = rt.alloc_dram_all_ch(ch_slots * 160u * 8192u);
    sc.x_act_addr = rt.alloc_dram_all_ch(nc * ch_slots * 40u * 8192u);
    sc.x_tok_addr = rt.alloc_dram_all_ch(((max_chunk + 7u) >> 3) * 5120u);
    sc.proj_out_addr = rt.alloc_dram_all_ch(m_per_ch * 66u * 8192u);
    sc.sub_in_addr = rt.alloc_dram_all_ch(m_per_ch * 24u * 8192u);
    sc.rs_src_addr = rt.alloc_dram_all_ch(nc * ch_slots * 40u * 8192u);
    sc.rs_dst_addr = rt.alloc_dram_all_ch(std::max(nc * ch_slots * 40u * 8192u,
                                                   nc * m_per_ch * (40u / nc) * 8192u));
    sc.aux_work_bytes = (nc == 1u && max_chunk > 2048u) ? (38u * 1024u * 1024u) : (24u * 1024u * 1024u);
    sc.aux_work_addr = rt.alloc_dram_all_ch(sc.aux_work_bytes);
    return sc;
}

} // namespace q38pf_wt
