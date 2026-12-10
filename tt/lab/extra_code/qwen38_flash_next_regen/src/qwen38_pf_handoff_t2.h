// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Zero-Copy Single-Copy Track 3 Prefill -> Track 2 (`t2`) & Track 2 MTP-4 (`t2-mtp4`) Handoff!
// Reuses Track 3's EXACT single-copy 17.0 GB/chip BFP4 routed experts (`use_t2_moe_layout=true`), embeddings,
// LM head, RoPE, and prefilled GDN/QSA/PLE/MTP-48 GDDR6 states — ZERO routed-expert duplication!
#pragma once

#include "qwen38_pf_handoff.h"

namespace q38pf_ho {

inline void populate_t2_from_pf(q38pf_rt::Qwen38PfRuntime &pf_rt, const TtqFile &ttq, uint32_t max_layers,
                                uint32_t max_seq_len, bool load_mtp, const std::vector<PfLayerDesc> &pf_layers,
                                const PfGlobalDesc &pf_gd, const PfPleDesc &pf_ple, const PfLayerDesc &pf_mtp_ld,
                                std::vector<BmLayerDesc> &bm_layers, BmGlobalDesc &bm_gd, BmPleDesc &bm_ple) {
    // First populate Track 1-identical dense strip layout (Track 1 & Track 2 share identical dense strip format for
    // GR, GDN proj/out, QSA proj/out, router, shared expert, and PLE key/val!).
    std::vector<DecLayerDesc> d_layers;
    DecGlobalDesc d_gd{};
    DecPleDesc d_ple{};
    populate_t1_from_pf(pf_rt, ttq, max_layers, max_seq_len, pf_layers, pf_gd, pf_ple, d_layers, d_gd, d_ple, true);

    const size_t nc = pf_rt.num_chips();
    auto alloc_all = [&](uint32_t b) { return pf_rt.alloc_dram_all_ch(b); };
    auto &sess = pf_rt.session();

    // Helper: copy DecGrDesc -> BmGrDesc (exact same GDDR6 layout!).
    auto to_bm_gr = [](const DecGrDesc &g) -> BmGrDesc {
        BmGrDesc r{};
        r.hc_norm_addr = g.hc_norm_addr;
        r.down_dram_addr = g.down_dram_addr;
        r.up_dram_addr = g.up_dram_addr;
        r.down_strips = g.down_strips;
        return r;
    };

    bm_gd = {};
    bm_gd.max_seq_len = max_seq_len;
    bm_gd.max_batch = 1u;
    bm_gd.embed_dram_addr = pf_gd.embed_dram_addr;
    bm_gd.rope_addr = pf_gd.rope_addr;
    bm_gd.lm_head_addr = pf_gd.lm_head_addr;
    bm_gd.lm_head_strips = pf_gd.lm_head_strips;
    bm_gd.term_gr = to_bm_gr(d_gd.term_gr);
    if (!pf_rt.session().is_silicon()) {
        bm_gd.ttsim_hres_addr = alloc_all(4u * 2u * 40960u);
        bm_gd.ttsim_norm_addr = alloc_all(2u * 40960u);
    }

    bm_ple = {};
    if (pf_ple.enabled) {
        bm_ple.enabled = 1u;
        bm_ple.norm_key_addr = d_ple.norm_key_addr;
        bm_ple.norm_query_addr = d_ple.norm_query_addr;
        bm_ple.norm_conv_addr = d_ple.norm_conv_addr;
        bm_ple.conv_w_addr = d_ple.conv_w_addr;
        bm_ple.conv_hist_addr = d_ple.conv_hist_addr;
        bm_ple.key_proj_addr = d_ple.key_proj_addr;
        bm_ple.val_proj_addr = d_ple.val_proj_addr;
        if (load_mtp)
            bm_ple.ple_ckpt_addr = alloc_all(4u * 46080u);
    }

    const uint32_t max_blocks = (max_seq_len + 3u) / 4u;
    const uint32_t blks_per_ch = (((max_blocks + 7u) / 8u) + 15u) & ~15u;
    const uint32_t qsa_kv_stride = q38pf_rt::align64(blks_per_ch * TT_Q38_KV_BFP8_BLK_BYTES);
    const uint32_t qsa_ik_stride = q38pf_rt::align64(blks_per_ch * 256u);

    bm_layers.assign(TT_Q38_TOTAL_LAYERS, BmLayerDesc{});
    for (uint32_t l = 0u; l < max_layers; ++l) {
        const PfLayerDesc &pl = pf_layers[l];
        const DecLayerDesc &dl = d_layers[l];
        BmLayerDesc &bl = bm_layers[l];
        bl.is_qsa = pl.is_qsa;
        bl.sub_idx = pl.sub_idx;
        bl.attn_gr = to_bm_gr(dl.attn_gr);
        bl.mlp_gr = to_bm_gr(dl.mlp_gr);
        bl.proj_dram_addr = dl.proj_dram_addr;
        bl.proj_strips = dl.proj_strips;
        bl.out_dram_addr = dl.out_dram_addr;
        bl.param0_addr = pl.param0_addr;
        bl.gdn_conv_w_addr = pl.gdn_conv_w_addr;
        bl.state_addr = pl.state_addr;
        bl.aux_state_addr = pl.aux_state_addr;
        bl.idx_k_addr = pl.idx_k_addr;
        bl.router_dram_addr = dl.router_dram_addr;
        bl.router_half_bytes = dl.router_half_bytes;
        bl.router_wfmt = dl.router_wfmt;
        bl.sh_gu_dram_addr = dl.sh_gu_dram_addr;
        bl.sh_dn_dram_addr = dl.sh_dn_dram_addr;
        bl.sh_gu_strip_bytes = dl.sh_gu_strip_bytes;
        bl.sh_dn_strip_bytes = dl.sh_dn_strip_bytes;
        bl.sh_gu_wfmt = dl.sh_gu_wfmt;
        bl.sh_dn_wfmt = dl.sh_dn_wfmt;
        bl.moe_gu_dram_addr = pl.moe_gu_dram_addr;
        bl.moe_gu_half_addr = pl.moe_gu_half_addr;
        bl.moe_dn_dram_addr = pl.moe_dn_dram_addr;
        if (!pl.is_qsa) {
            bl.state_slot_stride = TT_Q38_GDN_V_HEADS * 8192u;
            bl.aux_slot_stride = 20u * 192u;
            if (load_mtp) {
                bl.state_ckpt_addr = alloc_all(4u * bl.state_slot_stride);
                bl.aux_ckpt_addr = alloc_all(4u * bl.aux_slot_stride);
            }
        } else {
            bl.state_slot_stride = qsa_kv_stride;
            bl.aux_slot_stride = qsa_ik_stride;
            if (load_mtp)
                bl.aux_ckpt_addr = alloc_all(4u * 10240u);
        }
    }

    // Layer 48 MTP: share Track 3's prefilled Layer-48 QSA KV cache, idx_k, QsaTail, norm weights, and upload
    // Layer-48 dense projections + Layer-48 MoE (1 layer only -> ~360 MB/chip) for full MTP-4 decode!
    if (load_mtp) {
        bm_gd.mtp_pre_norm_emb = pf_gd.mtp_pre_norm_emb;
        bm_gd.mtp_pre_norm_hid = pf_gd.mtp_pre_norm_hid;
        auto upload_bm_gr_t = [&](const std::string &pfx, bool has_inj) -> BmGrDesc {
            const auto *hc = (const uint16_t *)ttq.data(ttq.require(pfx + "hc_norm.weight"));
            const auto *dn = (const uint8_t *)ttq.data(ttq.require(pfx + "input_mix_weight_down.weight"));
            const auto *up = (const uint8_t *)ttq.data(ttq.require(pfx + "input_mix_weight_up.weight"));
            BmGrDesc gr{};
            gr.hc_norm_addr = alloc_all(TT_Q38_DIM * 2u);
            for (uint32_t s = 0u; s < 4u; ++s)
                for (size_t c = 0; c < nc; ++c)
                    sess.write_dram(c, s, gr.hc_norm_addr, hc + s * TT_Q38_DIM, TT_Q38_DIM * 2u);
            gr.down_strips = has_inj ? 21u : 20u;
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
            for (size_t c = 0; c < nc; ++c)
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    std::fill(ub.begin(), ub.end(), 0u);
                    for (uint32_t b = ch; b < blks; b += 8u)
                        for (uint32_t s = 0u; s < 4u; ++s)
                            std::memcpy(ub.data() + size_t(b >> 3) * kUpBlk + s * kUpSb,
                                        up + size_t(s * 160u + c * blks + b) * kUpSb, kUpSb);
                    sess.write_dram(c, ch, gr.up_dram_addr, ub.data(), ub.size());
                }
            return gr;
        };
        bm_gd.mtp_term_gr = upload_bm_gr_t("mtp.hyper_connection_mixer.", false);
        auto up_sharded_2560 = [&](const uint8_t *mat) -> uint32_t {
            constexpr uint32_t kSb = TT_Q38_DIM * 17u;
            const uint32_t blks = 160u / uint32_t(nc), bpc = (blks + 7u) / 8u;
            const uint32_t a = alloc_all(bpc * kSb);
            std::vector<uint8_t> buf(bpc * kSb, 0u);
            for (size_t c = 0; c < nc; ++c)
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    std::fill(buf.begin(), buf.end(), 0u);
                    for (uint32_t b = ch; b < blks; b += 8u)
                        std::memcpy(buf.data() + size_t(b >> 3) * kSb, mat + size_t(c * blks + b) * kSb, kSb);
                    sess.write_dram(c, ch, a, buf.data(), buf.size());
                }
            return a;
        };
        bm_gd.mtp_fc_emb_addr = up_sharded_2560((const uint8_t *)ttq.data(ttq.require("mtp.fc_embedding.weight")));
        bm_gd.mtp_fc_hid_addr = up_sharded_2560((const uint8_t *)ttq.data(ttq.require("mtp.fc_hidden.weight")));

        // Layer 48 MTP: share Track 3's prefilled QSA KV/idx_k/QsaTail + upload L48 dense QSA & MoE!
        BmLayerDesc &ml = bm_layers[48];
        ml.is_qsa = 1u;
        ml.sub_idx = 12u;
        ml.attn_gr = upload_bm_gr_t("mtp.layers.0.attn_hyper_connection.", true);
        ml.mlp_gr = upload_bm_gr_t("mtp.layers.0.mlp_hyper_connection.", true);
        ml.param0_addr = pf_mtp_ld.param0_addr;
        ml.state_addr = pf_mtp_ld.state_addr;
        ml.aux_state_addr = pf_mtp_ld.aux_state_addr;
        ml.idx_k_addr = pf_mtp_ld.idx_k_addr;
        ml.state_slot_stride = qsa_kv_stride;
        ml.aux_slot_stride = qsa_ik_stride;
        ml.aux_ckpt_addr = alloc_all(4u * 10240u);
        // L48 QSA dense proj + out & L48 MoE via single-copy `upload_pf_moe(..., use_t2_moe_layout=true)`!
        PfLayerDesc tmp_pf{};
        q38pf_wt::upload_pf_moe(pf_rt, ttq, "mtp.layers.0.", TT_Q38_WFMT_BFP8, TT_Q38_WFMT_BFP4, tmp_pf, true, true);
        // Reuse Track 1-format dense QSA+MoE strip helper for Layer 48 only!
        std::vector<PfLayerDesc> l48_pf(1, pf_mtp_ld);
        l48_pf[0].is_qsa = 1u;
        l48_pf[0].moe_gu_dram_addr = tmp_pf.moe_gu_dram_addr;
        l48_pf[0].moe_gu_half_addr = tmp_pf.moe_gu_half_addr;
        l48_pf[0].moe_dn_dram_addr = tmp_pf.moe_dn_dram_addr;
        // Upload L48 QSA proj/out + router + shared expert directly:
        constexpr uint32_t kSb = TT_Q38_DIM * 17u;
        const std::string pfx = "mtp.layers.0.";
        const auto *qb = (const uint8_t *)ttq.data(ttq.require(pfx + "self_attn.q_proj.weight"));
        const auto *kb = (const uint8_t *)ttq.data(ttq.require(pfx + "self_attn.k_proj.weight"));
        const auto *vb = (const uint8_t *)ttq.data(ttq.require(pfx + "self_attn.v_proj.weight"));
        const auto *iq = (const uint8_t *)ttq.data(ttq.require(pfx + "self_attn.indexer.index_qk_proj.weight"));
        const auto *ob_src = (const uint8_t *)ttq.data(ttq.require(pfx + "self_attn.o_proj.weight"));
        ml.proj_strips = 264u;
        const uint32_t ppc = (264u + 7u) / 8u;
        ml.proj_dram_addr = alloc_all(ppc * kSb);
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
                sess.write_dram(c, ch, ml.proj_dram_addr, cb.data(), cb.size());
            }
        }
        const uint32_t blks = 160u / uint32_t(nc), bpc = (blks + 7u) / 8u;
        const uint32_t out_k = uint32_t(nc) * TT_Q38_QSA_Q_DIM, hk = out_k / 2u, hb = hk * 17u;
        const uint32_t ot = blks * 2u, opc = (ot + 7u) / 8u;
        ml.out_dram_addr = alloc_all(opc * hb);
        std::vector<uint8_t> ob(opc * hb, 0u), sl(hb);
        for (size_t c = 0; c < nc; ++c)
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                std::fill(ob.begin(), ob.end(), 0u);
                for (uint32_t t = ch; t < ot; t += 8u) {
                    const uint8_t *src = ob_src + size_t(c * blks + (t >> 1)) * out_k * 17u;
                    if (nc == 4u) {
                        const uint32_t st = hk / 32u, sb = st * 272u;
                        q38wt::slice_strip_cols_contig(src, out_k / 16u, TT_Q38_WFMT_BFP8, (t & 1u) * 2u * st, st,
                                                       sl.data());
                        q38wt::slice_strip_cols_contig(src, out_k / 16u, TT_Q38_WFMT_BFP8, (t & 1u) * 2u * st + st, st,
                                                       sl.data() + sb);
                    } else {
                        q38wt::slice_strip_cols_contig(src, out_k / 16u, TT_Q38_WFMT_BFP8, (t & 1u) * (hk / 16u),
                                                       hk / 16u, sl.data());
                    }
                    std::memcpy(ob.data() + size_t(t >> 3) * hb, sl.data(), hb);
                }
                sess.write_dram(c, ch, ml.out_dram_addr, ob.data(), ob.size());
            }
        ml.moe_gu_dram_addr = tmp_pf.moe_gu_dram_addr;
        ml.moe_gu_half_addr = tmp_pf.moe_gu_half_addr;
        ml.moe_dn_dram_addr = tmp_pf.moe_dn_dram_addr;
        // Router + shared expert for L48:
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
        ml.router_wfmt = TT_Q38_WFMT_BFP8;
        ml.router_half_bytes = q38pf_rt::align64(TT_Q38_DIM * 17u);
        const uint32_t rpc = (33u + 7u) / 8u;
        ml.router_dram_addr = alloc_all(rpc * ml.router_half_bytes);
        std::vector<uint8_t> rcb(rpc * ml.router_half_bytes, 0u), pk(TT_Q38_DIM * 17u);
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
                std::memcpy(rcb.data() + size_t(s >> 3) * ml.router_half_bytes, pk.data(), pk.size());
            }
            for (size_t c = 0; c < nc; ++c)
                sess.write_dram(c, ch, ml.router_dram_addr, rcb.data(), rcb.size());
        }
        ml.sh_gu_wfmt = TT_Q38_WFMT_BFP4;
        ml.sh_gu_strip_bytes = q38pf_rt::align64(TT_Q38_DIM * 9u);
        ml.sh_gu_dram_addr = alloc_all(((20u + 7u) / 8u) * ml.sh_gu_strip_bytes);
        std::vector<uint8_t> g4, u4, d4;
        q38dec_wt::requant_bfp8_to_bfp4(rsg, uint32_t(nc) * 10u, TT_Q38_DIM, g4);
        q38dec_wt::requant_bfp8_to_bfp4(rsu, uint32_t(nc) * 10u, TT_Q38_DIM, u4);
        const uint32_t dn_k = uint32_t(nc) * TT_Q38_MOE_INTER_CHIP;
        q38dec_wt::requant_bfp8_to_bfp4(rsd, 160u, dn_k, d4);
        std::vector<uint8_t> sgb(((20u + 7u) / 8u) * ml.sh_gu_strip_bytes, 0u);
        ml.sh_dn_wfmt = TT_Q38_WFMT_BFP4;
        ml.sh_dn_strip_bytes = q38pf_rt::align64(dn_k * 9u);
        ml.sh_dn_dram_addr = alloc_all(bpc * ml.sh_dn_strip_bytes);
        std::vector<uint8_t> sdb(bpc * ml.sh_dn_strip_bytes, 0u);
        for (size_t c = 0; c < nc; ++c)
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                std::fill(sgb.begin(), sgb.end(), 0u);
                for (uint32_t ss = ch; ss < 20u; ss += 8u) {
                    const uint8_t *sp = (ss < 10u) ? (g4.data() + (c * 10u + ss) * TT_Q38_DIM * 9u)
                                                   : (u4.data() + (c * 10u + ss - 10u) * TT_Q38_DIM * 9u);
                    std::memcpy(sgb.data() + size_t(ss >> 3) * ml.sh_gu_strip_bytes, sp, TT_Q38_DIM * 9u);
                }
                sess.write_dram(c, ch, ml.sh_gu_dram_addr, sgb.data(), sgb.size());
                std::fill(sdb.begin(), sdb.end(), 0u);
                for (uint32_t b = ch; b < blks; b += 8u)
                    std::memcpy(sdb.data() + size_t(b >> 3) * ml.sh_dn_strip_bytes,
                                d4.data() + size_t(c * blks + b) * dn_k * 9u, dn_k * 9u);
                sess.write_dram(c, ch, ml.sh_dn_dram_addr, sdb.data(), sdb.size());
            }
    }
}

} // namespace q38pf_ho
