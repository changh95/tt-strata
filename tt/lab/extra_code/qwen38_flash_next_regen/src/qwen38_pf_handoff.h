// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Zero-Copy Single-Copy Track 3 Prefill -> Track 1 Decode (`t1`) & Track 2 MTP-4 (`t2-mtp4`) Handoff!
// - Uploads Track 1 / Track 2 dense strip weights ONLY while reusing Track 3's EXACT single-copy 17 GB/chip routed
//   experts, embeddings, LM head, RoPE, and prefilled GDN/QSA/PLE GDDR6 states!
// - Cleanly parks TRISC0/1/2, swaps BRISC firmware on the SAME live `TtQb2Session` (~1 ms!), and runs decode!
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "qwen38_bm_check.h"
#include "qwen38_bm_rt.h"
#include "qwen38_bm_weights_ttq.h"
#include "qwen38_dec_check.h"
#include "qwen38_dec_rt.h"
#include "qwen38_dec_weights_ttq.h"
#include "qwen38_hf_tok.h"
#include "qwen38_pf_weights_all.h"

namespace q38pf_ho {

// Upload Track 1 dense strips ONLY, pointing routed experts, states, embed, lm_head, rope, and PLE hist directly
// to Track 3's single-copy GDDR6 allocations (ZERO routed-expert duplication!).
inline void populate_t1_from_pf(q38pf_rt::Qwen38PfRuntime &pf_rt, const TtqFile &ttq, uint32_t max_layers,
                                uint32_t max_seq_len, const std::vector<PfLayerDesc> &pf_layers,
                                const PfGlobalDesc &pf_gd, const PfPleDesc &pf_ple,
                                std::vector<DecLayerDesc> &dec_layers, DecGlobalDesc &dec_gd, DecPleDesc &dec_ple,
                                bool bm_2seg_out = false) {
    // Temporarily borrow session into a lightweight DecRuntime allocator? Even cleaner: write using pf_rt's allocator!
    const size_t nc = pf_rt.num_chips();
    auto alloc_all = [&](uint32_t b) { return pf_rt.alloc_dram_all_ch(b); };
    auto &sess = pf_rt.session();

    auto upload_t1_gr_dense = [&](const std::string &pfx, bool has_inj, uint32_t shared_hc) -> DecGrDesc {
        DecGrDesc gr{};
        gr.hc_norm_addr = shared_hc;
        gr.down_strips = has_inj ? 21u : 20u;
        const auto *dn = (const uint8_t *)ttq.data(ttq.require(pfx + "input_mix_weight_down.weight"));
        const auto *up = (const uint8_t *)ttq.data(ttq.require(pfx + "input_mix_weight_up.weight"));
        constexpr uint32_t kPartB = 2048u * 17u;
        std::vector<uint8_t> inj_s;
        if (has_inj) {
            const auto *ij = (const uint16_t *)ttq.data(ttq.require(pfx + "block_inject_weight.weight"));
            std::vector<float> f(16u * 10240u, 0.0f);
            for (uint32_t s = 0u; s < 4u; ++s)
                for (uint32_t k = 0u; k < 10240u; ++k)
                    f[s * 10240u + k] = q38_bf16_to_f32(ij[s * 10240u + k]);
            inj_s.resize(10240u * 17u);
            pack_bfp8_qstrip(f.data(), 10240u, inj_s.data());
        }
        const uint32_t max_sc = (gr.down_strips + uint32_t(nc) - 1u) / uint32_t(nc);
        const uint32_t ppc = (max_sc * 5u + 7u) / 8u;
        gr.down_dram_addr = alloc_all(ppc * kPartB);
        std::vector<uint8_t> cb(ppc * kPartB, 0u);
        for (size_t c = 0; c < nc; ++c) {
            const uint32_t s0 = (gr.down_strips * uint32_t(c)) / uint32_t(nc);
            const uint32_t s1 = (gr.down_strips * uint32_t(c + 1u)) / uint32_t(nc), scnt = s1 - s0;
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                std::fill(cb.begin(), cb.end(), 0u);
                for (uint32_t t = ch; t < scnt * 5u; t += 8u) {
                    const uint32_t part = t / scnt, gs = s0 + (t - part * scnt);
                    const uint8_t *src = (gs < 20u) ? (dn + size_t(gs) * 10240u * 17u) : inj_s.data();
                    std::memcpy(cb.data() + size_t(t >> 3) * kPartB, src + size_t(part) * kPartB, kPartB);
                }
                sess.write_dram(c, ch, gr.down_dram_addr, cb.data(), cb.size());
            }
        }
        constexpr uint32_t kUpSb = 320u * 17u, kUpBlk = 4u * kUpSb;
        const uint32_t blks = 160u / uint32_t(nc), bpc = (blks + 7u) / 8u;
        gr.up_dram_addr = alloc_all(bpc * kUpBlk);
        std::vector<uint8_t> ub(bpc * kUpBlk, 0u);
        for (size_t c = 0; c < nc; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                std::fill(ub.begin(), ub.end(), 0u);
                for (uint32_t b = ch; b < blks; b += 8u)
                    for (uint32_t s = 0u; s < 4u; ++s)
                        std::memcpy(ub.data() + size_t(b >> 3) * kUpBlk + s * kUpSb,
                                    up + size_t(s * 160u + c * blks + b) * kUpSb, kUpSb);
                sess.write_dram(c, ch, gr.up_dram_addr, ub.data(), ub.size());
            }
        }
        return gr;
    };

    // Global & PLE (100% shared embed, rope, lm_head, PLE norms/conv_w/conv_hist!)
    dec_gd = {};
    dec_gd.max_seq_len = max_seq_len;
    dec_gd.embed_dram_addr = pf_gd.embed_dram_addr;
    dec_gd.rope_addr = pf_gd.rope_addr;
    dec_gd.lm_head_addr = pf_gd.lm_head_addr;
    dec_gd.lm_head_strips = pf_gd.lm_head_strips;
    dec_gd.term_gr = upload_t1_gr_dense("model.language_model.hyper_connection_mixer.", false, pf_gd.term_gr.hc_norm_addr);

    dec_ple = {};
    if (pf_ple.enabled) {
        dec_ple.enabled = 1u;
        dec_ple.norm_key_addr = pf_ple.norm_key_addr;
        dec_ple.norm_query_addr = pf_ple.norm_query_addr;
        dec_ple.norm_conv_addr = pf_ple.norm_conv_addr;
        dec_ple.conv_w_addr = pf_ple.conv_w_addr;
        dec_ple.conv_hist_addr = pf_ple.conv_hist_addr;
        constexpr uint32_t kSb = TT_Q38_DIM * 17u;
        const auto *kp = (const uint8_t *)ttq.data(ttq.require("model.language_model.layers.1.ple.key_proj.weight"));
        const auto *vp = (const uint8_t *)ttq.data(ttq.require("model.language_model.layers.1.ple.value_proj.weight"));
        const uint32_t ks = 640u / uint32_t(nc), vs = 160u / uint32_t(nc);
        const uint32_t kpc = (ks + 7u) / 8u, vpc = (vs + 7u) / 8u;
        dec_ple.key_proj_addr = alloc_all(kpc * kSb);
        dec_ple.val_proj_addr = alloc_all(vpc * kSb);
        std::vector<uint8_t> kb(kpc * kSb, 0u), vb(vpc * kSb, 0u);
        for (size_t c = 0; c < nc; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                std::fill(kb.begin(), kb.end(), 0u);
                for (uint32_t s = ch; s < ks; s += 8u)
                    std::memcpy(kb.data() + size_t(s >> 3) * kSb, kp + (c * ks + s) * kSb, kSb);
                sess.write_dram(c, ch, dec_ple.key_proj_addr, kb.data(), kb.size());
                std::fill(vb.begin(), vb.end(), 0u);
                for (uint32_t s = ch; s < vs; s += 8u)
                    std::memcpy(vb.data() + size_t(s >> 3) * kSb, vp + (c * vs + s) * kSb, kSb);
                sess.write_dram(c, ch, dec_ple.val_proj_addr, vb.data(), vb.size());
            }
        }
    }

    // 48 layers: share ALL routed experts + states, upload ONLY dense strips!
    dec_layers.assign(TT_Q38_TOTAL_LAYERS, DecLayerDesc{});
    constexpr uint32_t kSb = TT_Q38_DIM * 17u;
    const uint32_t blks = 160u / uint32_t(nc), bpc = (blks + 7u) / 8u;
    for (uint32_t l = 0u; l < max_layers; ++l) {
        const std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
        const PfLayerDesc &pl = pf_layers[l];
        DecLayerDesc &dl = dec_layers[l];
        dl.is_qsa = pl.is_qsa;
        dl.sub_idx = pl.sub_idx;
        dl.attn_gr = upload_t1_gr_dense(pfx + "attn_hyper_connection.", true, pl.attn_gr.hc_norm_addr);
        dl.mlp_gr = upload_t1_gr_dense(pfx + "mlp_hyper_connection.", true, pl.mlp_gr.hc_norm_addr);
        // Share ALL states, params, and SINGLE-COPY routed experts!
        dl.param0_addr = pl.param0_addr;
        dl.gdn_conv_w_addr = pl.gdn_conv_w_addr;
        dl.state_addr = pl.state_addr;
        dl.aux_state_addr = pl.aux_state_addr;
        dl.idx_k_addr = pl.idx_k_addr;
        dl.moe_gu_dram_addr = pl.moe_gu_dram_addr;
        dl.moe_dn_dram_addr = pl.moe_dn_dram_addr;

        // Dense attention proj + out strips:
        if (!pl.is_qsa) {
            const auto *qkv_b = (const uint8_t *)ttq.data(ttq.require(pfx + "linear_attn.in_proj_qkv.weight"));
            const auto *z_b = (const uint8_t *)ttq.data(ttq.require(pfx + "linear_attn.in_proj_z.weight"));
            const auto *a_b = (const uint8_t *)ttq.data(ttq.require(pfx + "linear_attn.in_proj_a.weight"));
            const auto *b_b = (const uint8_t *)ttq.data(ttq.require(pfx + "linear_attn.in_proj_b.weight"));
            const auto *o_b = (const uint8_t *)ttq.data(ttq.require(pfx + "linear_attn.out_proj.weight"));
            dl.proj_strips = 258u;
            const uint32_t ppc = (258u + 7u) / 8u;
            dl.proj_dram_addr = alloc_all(ppc * kSb);
            std::vector<uint8_t> pc(258u * kSb), cb(ppc * kSb, 0u);
            std::vector<float> ba(16u * TT_Q38_DIM), bb(16u * TT_Q38_DIM);
            for (size_t c = 0; c < nc; ++c) {
                std::memcpy(pc.data() + 0u * kSb, qkv_b + c * 32u * kSb, 32u * kSb);
                std::memcpy(pc.data() + 32u * kSb, qkv_b + (128u + c * 32u) * kSb, 32u * kSb);
                std::memcpy(pc.data() + 64u * kSb, qkv_b + (256u + c * 96u) * kSb, 96u * kSb);
                std::memcpy(pc.data() + 160u * kSb, z_b + c * 96u * kSb, 96u * kSb);
                std::fill(ba.begin(), ba.end(), 0.0f);
                std::fill(bb.begin(), bb.end(), 0.0f);
                for (uint32_t vh = 0u; vh < 12u; ++vh) {
                    const uint32_t gvh = uint32_t(c) * 12u + vh;
                    q38wt::unpack_bfp8_strip_row(a_b + (gvh / 16u) * kSb, TT_Q38_DIM, gvh % 16u, ba.data() + vh * TT_Q38_DIM);
                    q38wt::unpack_bfp8_strip_row(b_b + (gvh / 16u) * kSb, TT_Q38_DIM, gvh % 16u, bb.data() + vh * TT_Q38_DIM);
                }
                pack_bfp8_qstrip(ba.data(), TT_Q38_DIM, pc.data() + 256u * kSb);
                pack_bfp8_qstrip(bb.data(), TT_Q38_DIM, pc.data() + 257u * kSb);
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    std::fill(cb.begin(), cb.end(), 0u);
                    for (uint32_t s = ch; s < 258u; s += 8u)
                        std::memcpy(cb.data() + size_t(s >> 3) * kSb, pc.data() + size_t(s) * kSb, kSb);
                    sess.write_dram(c, ch, dl.proj_dram_addr, cb.data(), cb.size());
                }
            }
            const uint32_t out_k = uint32_t(nc) * TT_Q38_GDN_V_DIM, hk = out_k / 2u, hb = hk * 17u;
            const uint32_t ot = blks * 2u, opc = (ot + 7u) / 8u;
            dl.out_dram_addr = alloc_all(opc * hb);
            std::vector<uint8_t> ob(opc * hb, 0u), sl(hb);
            for (size_t c = 0; c < nc; ++c) {
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    std::fill(ob.begin(), ob.end(), 0u);
                    for (uint32_t t = ch; t < ot; t += 8u) {
                        const uint8_t *src = o_b + size_t(c * blks + (t >> 1)) * out_k * 17u;
                        if (bm_2seg_out && nc == 4u) {
                            const uint32_t st = hk / 32u, sb = st * 272u;
                            q38wt::slice_strip_cols_contig(src, out_k / 16u, TT_Q38_WFMT_BFP8, (t & 1u) * 2u * st, st,
                                                           sl.data());
                            q38wt::slice_strip_cols_contig(src, out_k / 16u, TT_Q38_WFMT_BFP8,
                                                           (t & 1u) * 2u * st + st, st, sl.data() + sb);
                        } else {
                            q38wt::slice_strip_cols_contig(src, out_k / 16u, TT_Q38_WFMT_BFP8, (t & 1u) * (hk / 16u),
                                                           hk / 16u, sl.data());
                        }
                        std::memcpy(ob.data() + size_t(t >> 3) * hb, sl.data(), hb);
                    }
                    sess.write_dram(c, ch, dl.out_dram_addr, ob.data(), ob.size());
                }
            }
        } else {
            const auto *qb = (const uint8_t *)ttq.data(ttq.require(pfx + "self_attn.q_proj.weight"));
            const auto *kb = (const uint8_t *)ttq.data(ttq.require(pfx + "self_attn.k_proj.weight"));
            const auto *vb = (const uint8_t *)ttq.data(ttq.require(pfx + "self_attn.v_proj.weight"));
            const auto *iq = (const uint8_t *)ttq.data(ttq.require(pfx + "self_attn.indexer.index_qk_proj.weight"));
            const auto *ob_src = (const uint8_t *)ttq.data(ttq.require(pfx + "self_attn.o_proj.weight"));
            dl.proj_strips = 264u;
            const uint32_t ppc = (264u + 7u) / 8u;
            dl.proj_dram_addr = alloc_all(ppc * kSb);
            std::vector<uint8_t> pc(264u * kSb), cb(ppc * kSb, 0u);
            for (size_t c = 0; c < nc; ++c) {
                for (uint32_t lh = 0u; lh < 6u; ++lh) {
                    const uint32_t gh = uint32_t(c) * 6u + lh;
                    std::memcpy(pc.data() + lh * 16u * kSb, qb + gh * 32u * kSb, 16u * kSb);
                    std::memcpy(pc.data() + (96u + lh * 16u) * kSb, qb + (gh * 32u + 16u) * kSb, 16u * kSb);
                }
                const uint32_t kvh = (c < 2u) ? 0u : 1u;
                std::memcpy(pc.data() + 192u * kSb, kb + kvh * 16u * kSb, 16u * kSb);
                std::memcpy(pc.data() + 208u * kSb, vb + kvh * 16u * kSb, 16u * kSb);
                std::memcpy(pc.data() + 224u * kSb, iq, 40u * kSb);
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    std::fill(cb.begin(), cb.end(), 0u);
                    for (uint32_t s = ch; s < 264u; s += 8u)
                        std::memcpy(cb.data() + size_t(s >> 3) * kSb, pc.data() + size_t(s) * kSb, kSb);
                    sess.write_dram(c, ch, dl.proj_dram_addr, cb.data(), cb.size());
                }
            }
            const uint32_t out_k = uint32_t(nc) * TT_Q38_QSA_Q_DIM, hk = out_k / 2u, hb = hk * 17u;
            const uint32_t ot = blks * 2u, opc = (ot + 7u) / 8u;
            dl.out_dram_addr = alloc_all(opc * hb);
            std::vector<uint8_t> ob(opc * hb, 0u), sl(hb);
            for (size_t c = 0; c < nc; ++c) {
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    std::fill(ob.begin(), ob.end(), 0u);
                    for (uint32_t t = ch; t < ot; t += 8u) {
                        const uint8_t *src = ob_src + size_t(c * blks + (t >> 1)) * out_k * 17u;
                        if (bm_2seg_out && nc == 4u) {
                            const uint32_t st = hk / 32u, sb = st * 272u;
                            q38wt::slice_strip_cols_contig(src, out_k / 16u, TT_Q38_WFMT_BFP8, (t & 1u) * 2u * st, st,
                                                           sl.data());
                            q38wt::slice_strip_cols_contig(src, out_k / 16u, TT_Q38_WFMT_BFP8,
                                                           (t & 1u) * 2u * st + st, st, sl.data() + sb);
                        } else {
                            q38wt::slice_strip_cols_contig(src, out_k / 16u, TT_Q38_WFMT_BFP8, (t & 1u) * (hk / 16u),
                                                           hk / 16u, sl.data());
                        }
                        std::memcpy(ob.data() + size_t(t >> 3) * hb, sl.data(), hb);
                    }
                    sess.write_dram(c, ch, dl.out_dram_addr, ob.data(), ob.size());
                }
            }
        }
        // Dense MoE router (BFP8) + shared expert (BFP4) strips for Track 1:
        // These dev-tool uploaders keep the 512-expert, 33-strip router and zero-filled decode descriptors (= top-10); Q-L B1b's
        // runtime E / K is the serving loader's.
        if (ttq.require(pfx + "mlp.gate.weight").shape[0] != TT_Q38_NUM_EXPERTS || ttq_header_top_k(ttq.header()) != 10u) {
            throw std::runtime_error(pfx + "mlp.gate.weight: the prefill handoff dev tool supports 512 routed experts, top-10 only");
        }
        const auto *gw = (const uint16_t *)ttq.data(ttq.require(pfx + "mlp.gate.weight"));
        const auto *sgw = (const uint16_t *)ttq.data(ttq.require(pfx + "mlp.shared_expert_gate.weight"));
        const auto *rsg = (const uint8_t *)ttq.data(ttq.require(pfx + "mlp.shared_expert.gate_proj.weight"));
        const auto *rsu = (const uint8_t *)ttq.data(ttq.require(pfx + "mlp.shared_expert.up_proj.weight"));
        const auto *rsd = (const uint8_t *)ttq.data(ttq.require(pfx + "mlp.shared_expert.down_proj.weight"));
        dl.router_wfmt = TT_Q38_WFMT_BFP8;
        dl.router_half_bytes = q38pf_rt::align64(TT_Q38_DIM * 17u);
        const uint32_t rpc = (33u + 7u) / 8u;
        dl.router_dram_addr = alloc_all(rpc * dl.router_half_bytes);
        std::vector<uint8_t> rcb(rpc * dl.router_half_bytes, 0u), pk(TT_Q38_DIM * 17u);
        std::vector<float> fr(16u * TT_Q38_DIM);
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(rcb.begin(), rcb.end(), 0u);
            for (uint32_t s = ch; s < 33u; s += 8u) {
                std::fill(fr.begin(), fr.end(), 0.0f);
                const uint32_t nr = (s < 32u) ? 16u : 1u;
                for (uint32_t r = 0u; r < nr; ++r) {
                    const uint16_t *src = (s < 32u) ? (gw + size_t(s * 16u + r) * TT_Q38_DIM) : sgw;
                    for (uint32_t k = 0u; k < TT_Q38_DIM; ++k)
                        fr[r * TT_Q38_DIM + k] = q38_bf16_to_f32(src[k]);
                }
                pack_bfp8_qstrip(fr.data(), TT_Q38_DIM, pk.data());
                std::memcpy(rcb.data() + size_t(s >> 3) * dl.router_half_bytes, pk.data(), pk.size());
            }
            for (size_t c = 0; c < nc; ++c)
                sess.write_dram(c, ch, dl.router_dram_addr, rcb.data(), rcb.size());
        }
        dl.sh_gu_wfmt = TT_Q38_WFMT_BFP4;
        dl.sh_gu_strip_bytes = q38pf_rt::align64(TT_Q38_DIM * 9u);
        dl.sh_gu_dram_addr = alloc_all(((20u + 7u) / 8u) * dl.sh_gu_strip_bytes);
        std::vector<uint8_t> g4, u4, d4;
        q38dec_wt::requant_bfp8_to_bfp4(rsg, uint32_t(nc) * 10u, TT_Q38_DIM, g4);
        q38dec_wt::requant_bfp8_to_bfp4(rsu, uint32_t(nc) * 10u, TT_Q38_DIM, u4);
        const uint32_t dn_k = uint32_t(nc) * TT_Q38_MOE_INTER_CHIP;
        q38dec_wt::requant_bfp8_to_bfp4(rsd, 160u, dn_k, d4);
        std::vector<uint8_t> sgb(((20u + 7u) / 8u) * dl.sh_gu_strip_bytes, 0u);
        dl.sh_dn_wfmt = TT_Q38_WFMT_BFP4;
        dl.sh_dn_strip_bytes = q38pf_rt::align64(dn_k * 9u);
        dl.sh_dn_dram_addr = alloc_all(bpc * dl.sh_dn_strip_bytes);
        std::vector<uint8_t> sdb(bpc * dl.sh_dn_strip_bytes, 0u);
        for (size_t c = 0; c < nc; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                std::fill(sgb.begin(), sgb.end(), 0u);
                for (uint32_t ss = ch; ss < 20u; ss += 8u) {
                    const uint8_t *sp = (ss < 10u) ? (g4.data() + (c * 10u + ss) * TT_Q38_DIM * 9u)
                                                   : (u4.data() + (c * 10u + ss - 10u) * TT_Q38_DIM * 9u);
                    std::memcpy(sgb.data() + size_t(ss >> 3) * dl.sh_gu_strip_bytes, sp, TT_Q38_DIM * 9u);
                }
                sess.write_dram(c, ch, dl.sh_gu_dram_addr, sgb.data(), sgb.size());
                std::fill(sdb.begin(), sdb.end(), 0u);
                for (uint32_t b = ch; b < blks; b += 8u)
                    std::memcpy(sdb.data() + size_t(b >> 3) * dl.sh_dn_strip_bytes,
                                d4.data() + size_t(c * blks + b) * dn_k * 9u, dn_k * 9u);
                sess.write_dram(c, ch, dl.sh_dn_dram_addr, sdb.data(), sdb.size());
            }
        }
    }
}

} // namespace q38pf_ho
