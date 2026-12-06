// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// GDN, QSA, PLE, and Global/MTP real-weight TTQ uploaders for Qwen3.8-Flash-Next TP4 on QuietBox 2.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "qwen38_weights.h"

namespace q38wt {

inline void upload_gdn_weights(q38rt::Qwen38Runtime &rt, const TtqFile &ttq, const std::string &prefix,
                               Qwen38LayerDesc &ld, uint32_t max_batch = 1u) {
    const size_t nc = rt.num_chips();
    const uint32_t nw = rt.num_workers();
    const uint32_t sub_cnt = nw / TT_Q38_DRAM_CHANNELS;
    constexpr uint32_t kSb2560 = TT_Q38_DIM * 17u;

    // 1. Fused GDN qkv(160) + z(96) + ab(2) = 258 BFP8 strips into ld.m0 (1 matmul, 1 gather+mcast, 1 barrier!).
    const auto &rqkv = ttq.require(prefix + "linear_attn.in_proj_qkv.weight");
    const auto &rz = ttq.require(prefix + "linear_attn.in_proj_z.weight");
    const auto &ra = ttq.require(prefix + "linear_attn.in_proj_a.weight");
    const auto &rb = ttq.require(prefix + "linear_attn.in_proj_b.weight");
    const auto *qkv_base = (const uint8_t *)ttq.data(rqkv);
    const auto *z_base = (const uint8_t *)ttq.data(rz);
    const auto *a_base = (const uint8_t *)ttq.data(ra);
    const auto *b_base = (const uint8_t *)ttq.data(rb);
    std::vector<std::vector<uint8_t>> fused_c(nc, std::vector<uint8_t>(258u * kSb2560));
    std::vector<const uint8_t *> fused_p(nc);
    std::vector<float> blk_a(16u * TT_Q38_DIM), blk_b(16u * TT_Q38_DIM);
    for (size_t c = 0; c < nc; ++c) {
        std::memcpy(fused_c[c].data() + 0u * kSb2560, qkv_base + (c * 32u) * kSb2560, 32u * kSb2560);
        std::memcpy(fused_c[c].data() + 32u * kSb2560, qkv_base + (128u + c * 32u) * kSb2560, 32u * kSb2560);
        std::memcpy(fused_c[c].data() + 64u * kSb2560, qkv_base + (256u + c * 96u) * kSb2560, 96u * kSb2560);
        std::memcpy(fused_c[c].data() + 160u * kSb2560, z_base + c * 96u * kSb2560, 96u * kSb2560);
        std::fill(blk_a.begin(), blk_a.end(), 0.0f);
        std::fill(blk_b.begin(), blk_b.end(), 0.0f);
        for (uint32_t vh = 0u; vh < 12u; ++vh) {
            const uint32_t gvh = uint32_t(c) * 12u + vh;
            unpack_bfp8_strip_row(a_base + (gvh / 16u) * kSb2560, TT_Q38_DIM, gvh % 16u,
                                  blk_a.data() + vh * TT_Q38_DIM);
            unpack_bfp8_strip_row(b_base + (gvh / 16u) * kSb2560, TT_Q38_DIM, gvh % 16u,
                                  blk_b.data() + vh * TT_Q38_DIM);
        }
        pack_bfp8_qstrip(blk_a.data(), TT_Q38_DIM, fused_c[c].data() + 256u * kSb2560);
        pack_bfp8_qstrip(blk_b.data(), TT_Q38_DIM, fused_c[c].data() + 257u * kSb2560);
        fused_p[c] = fused_c[c].data();
    }
    ld.m0 = rt.upload_mat_strips(TT_Q38_DIM, 258u, TT_Q38_WFMT_BFP8, fused_p);
    ld.m1 = {};
    ld.m2 = {};

    // 4. out_proj (2560, 6144) -> slice column-tiles [c*96..+96] (K=1536).
    const auto &ro = ttq.require(prefix + "linear_attn.out_proj.weight");
    const auto *o_base = (const uint8_t *)ttq.data(ro);
    std::vector<std::vector<uint8_t>> o_c(nc, std::vector<uint8_t>(160u * TT_Q38_GDN_V_DIM * 17u));
    std::vector<const uint8_t *> o_p(nc);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t s = 0u; s < 160u; ++s) {
            slice_strip_cols_contig(o_base + size_t(s) * 6144u * 17u, 384u, TT_Q38_WFMT_BFP8, uint32_t(c) * 96u, 96u,
                                    o_c[c].data() + size_t(s) * TT_Q38_GDN_V_DIM * 17u);
        }
        o_p[c] = o_c[c].data();
    }
    ld.m3 = rt.upload_mat_strips(TT_Q38_GDN_V_DIM, 160u, TT_Q38_WFMT_BFP8, o_p);

    // 5. param0 (A_log[12 F32] + dt_bias[12 F32] + norm_w[128 BF16]), conv1d_w striped, zero conv_hist & GDN state.
    const auto &ral = ttq.require(prefix + "linear_attn.A_log");
    const auto &rdb = ttq.require(prefix + "linear_attn.dt_bias");
    const auto &rnw = ttq.require(prefix + "linear_attn.norm.weight");
    const auto &rcw = ttq.require(prefix + "linear_attn.conv1d.weight");
    const auto *cw_full = (const uint16_t *)ttq.data(rcw);

    ld.param0_addr = rt.alloc_dram_ch0(384u);
    const uint32_t max_qkv_s = ld.m0.max_strips_per_w;
    const uint32_t hist_ch_bytes = (sub_cnt * max_qkv_s * 192u + 63u) & ~63u;
    const uint32_t state_ch_bytes = TT_Q38_GDN_V_HEADS * 8192u;
    ld.gdn_conv_w_addr = rt.alloc_dram_all_ch(sub_cnt * max_qkv_s * 128u);
    ld.aux_state_addr = rt.alloc_dram_all_ch(max_batch * hist_ch_bytes);
    ld.state_addr = rt.alloc_dram_all_ch(max_batch * state_ch_bytes);
    ld.state_slot_stride = state_ch_bytes;
    ld.idx_slot_stride = hist_ch_bytes;
    ld.state_ckpt_addr = rt.alloc_dram_all_ch(4u * state_ch_bytes);
    ld.aux_ckpt_addr = rt.alloc_dram_all_ch(4u * hist_ch_bytes);

    std::vector<uint16_t> cw_slice(TT_Q38_GDN_QKV_DIM * 4u);
    std::vector<uint8_t> cw_ch(sub_cnt * max_qkv_s * 128u, 0u);
    std::vector<uint8_t> z_hist(max_batch * hist_ch_bytes, 0u);
    std::vector<uint8_t> z_state(max_batch * state_ch_bytes, 0u);
    uint16_t nw_bf16[TT_Q38_GDN_HEAD_DIM]{};
    read_ttq_bf16_slice(ttq, rnw, 0u, TT_Q38_GDN_HEAD_DIM, nw_bf16);
    for (size_t c = 0; c < nc; ++c) {
        uint8_t p0[384]{};
        float al_f[12], db_f[12];
        read_ttq_f32_slice(ttq, ral, c * 12u, 12u, al_f);
        read_ttq_f32_slice(ttq, rdb, c * 12u, 12u, db_f);
        std::memcpy(p0, al_f, 48u);
        std::memcpy(p0 + 48u, db_f, 48u);
        std::memcpy(p0 + 96u, nw_bf16, 256u);
        rt.session().write_dram(c, 0u, ld.param0_addr, p0, sizeof(p0));

        std::memcpy(cw_slice.data() + 0u * 4u, cw_full + (c * 512u) * 4u, 512u * 8u);
        std::memcpy(cw_slice.data() + 512u * 4u, cw_full + (2048u + c * 512u) * 4u, 512u * 8u);
        std::memcpy(cw_slice.data() + 1024u * 4u, cw_full + (4096u + c * 1536u) * 4u, 1536u * 8u);
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(cw_ch.begin(), cw_ch.end(), 0u);
            for (uint32_t sub = 0u; sub < sub_cnt; ++sub) {
                const uint32_t w = ch * sub_cnt + sub;
                uint32_t s0 = 0u, s1 = 0u;
                q38_strip_range(258u, w, nw, s0, s1);
                if (s0 < 160u) {
                    const uint32_t ce = std::min(s1, 160u);
                    std::memcpy(cw_ch.data() + sub * max_qkv_s * 128u, cw_slice.data() + s0 * 16u * 4u,
                                (ce - s0) * 128u);
                }
            }
            rt.session().write_dram(c, ch, ld.gdn_conv_w_addr, cw_ch.data(), cw_ch.size());
            rt.session().write_dram(c, ch, ld.aux_state_addr, z_hist.data(), z_hist.size());
            rt.session().write_dram(c, ch, ld.state_addr, z_state.data(), z_state.size());
        }
    }
}

inline void upload_qsa_weights(q38rt::Qwen38Runtime &rt, const TtqFile &ttq, const std::string &prefix,
                               uint32_t max_seq_len, bool kv_bfp4, Qwen38LayerDesc &ld, uint32_t max_batch = 1u) {
    const size_t nc = rt.num_chips();
    constexpr uint32_t kSb2560 = TT_Q38_DIM * 17u;

    // 1. Fused QSA q(96) + gate(96) + kv(32) + idx_qk(40) = 264 BFP8 strips into ld.m0 (1 matmul, 1 gather+mcast!).
    const auto &rq = ttq.require(prefix + "self_attn.q_proj.weight");
    const auto &rk = ttq.require(prefix + "self_attn.k_proj.weight");
    const auto &rv = ttq.require(prefix + "self_attn.v_proj.weight");
    const auto &riqk = ttq.require(prefix + "self_attn.indexer.index_qk_proj.weight");
    const auto *q_base = (const uint8_t *)ttq.data(rq);
    std::vector<std::vector<uint8_t>> fused_c(nc, std::vector<uint8_t>(264u * kSb2560));
    std::vector<const uint8_t *> fused_p(nc);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t lh = 0u; lh < 6u; ++lh) {
            const uint32_t gh = uint32_t(c) * 6u + lh;
            std::memcpy(fused_c[c].data() + (0u + lh * 16u) * kSb2560, q_base + (gh * 32u + 0u) * kSb2560,
                        16u * kSb2560);
            std::memcpy(fused_c[c].data() + (96u + lh * 16u) * kSb2560, q_base + (gh * 32u + 16u) * kSb2560,
                        16u * kSb2560);
        }
        const uint32_t kvh = (c < 2u) ? 0u : 1u;
        std::memcpy(fused_c[c].data() + 192u * kSb2560, (const uint8_t *)ttq.data(rk) + kvh * 16u * kSb2560,
                    16u * kSb2560);
        std::memcpy(fused_c[c].data() + 208u * kSb2560, (const uint8_t *)ttq.data(rv) + kvh * 16u * kSb2560,
                    16u * kSb2560);
        std::memcpy(fused_c[c].data() + 224u * kSb2560, (const uint8_t *)ttq.data(riqk), 40u * kSb2560);
        fused_p[c] = fused_c[c].data();
    }
    ld.m0 = rt.upload_mat_strips(TT_Q38_DIM, 264u, TT_Q38_WFMT_BFP8, fused_p);
    ld.m1 = {};
    ld.m2 = {};
    ld.m4 = {};

    // 3. o_proj (2560, 6144) -> slice column-tiles [c*96..+96] (K=1536).
    const auto &ro = ttq.require(prefix + "self_attn.o_proj.weight");
    const auto *o_base = (const uint8_t *)ttq.data(ro);
    std::vector<std::vector<uint8_t>> o_c(nc, std::vector<uint8_t>(160u * TT_Q38_QSA_Q_DIM * 17u));
    std::vector<const uint8_t *> o_p(nc);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t s = 0u; s < 160u; ++s) {
            slice_strip_cols_contig(o_base + size_t(s) * 6144u * 17u, 384u, TT_Q38_WFMT_BFP8, uint32_t(c) * 96u, 96u,
                                    o_c[c].data() + size_t(s) * TT_Q38_QSA_Q_DIM * 17u);
        }
        o_p[c] = o_c[c].data();
    }
    ld.m3 = rt.upload_mat_strips(TT_Q38_QSA_Q_DIM, 160u, TT_Q38_WFMT_BFP8, o_p);

    // 5. param0 (q_norm, k_norm, idx_q_norm, idx_k_norm) + KV cache & indexer block cache allocation.
    const auto &rqn = ttq.require(prefix + "self_attn.q_norm.weight");
    const auto &rkn = ttq.require(prefix + "self_attn.k_norm.weight");
    const auto &riqn = ttq.require(prefix + "self_attn.indexer.q_layernorm.weight");
    const auto &rikn = ttq.require(prefix + "self_attn.indexer.k_layernorm.weight");
    uint8_t p0[1536]{};
    std::memcpy(p0, ttq.data(rqn), 512u);
    std::memcpy(p0 + 512u, ttq.data(rkn), 512u);
    std::memcpy(p0 + 1024u, ttq.data(riqn), 256u);
    std::memcpy(p0 + 1280u, ttq.data(rikn), 256u);
    ld.param0_addr = rt.alloc_dram_ch0(1536u);
    ld.aux_state_addr = rt.alloc_dram_ch0(max_batch * 10240u);
    ld.aux_ckpt_addr = rt.alloc_dram_ch0(4u * 10240u);
    const uint32_t max_blocks = (max_seq_len + 3u) / 4u;
    const uint32_t blks_per_ch = (((max_blocks + 7u) / 8u) + 15u) & ~15u;
    const uint32_t blk_bytes = kv_bfp4 ? TT_Q38_KV_BFP4_BLK_BYTES : TT_Q38_KV_BFP8_BLK_BYTES;
    const uint32_t kv_slot_bytes = (blks_per_ch * blk_bytes + 63u) & ~63u;
    const uint32_t idx_slot_bytes = (blks_per_ch * 256u + 63u) & ~63u;
    ld.state_addr = rt.alloc_dram_all_ch(max_batch * kv_slot_bytes);
    ld.idx_k_blocks_addr = rt.alloc_dram_all_ch(max_batch * idx_slot_bytes) | 1u; // bit 0 = 16-blk BF16 strip layout!
    ld.state_slot_stride = kv_slot_bytes;
    ld.idx_slot_stride = idx_slot_bytes;
    std::vector<uint8_t> z_tail(max_batch * 10240u, 0u);
    for (size_t c = 0; c < nc; ++c) {
        rt.session().write_dram(c, 0u, ld.param0_addr, p0, sizeof(p0));
        rt.session().write_dram(c, 0u, ld.aux_state_addr, z_tail.data(), z_tail.size());
    }
}

inline Qwen38PleDesc upload_ple_weights(q38rt::Qwen38Runtime &rt, const TtqFile &ttq, uint32_t max_batch = 1u) {
    const size_t nc = rt.num_chips();
    const std::string p = "model.language_model.layers.1.ple.";
    Qwen38PleDesc ple{};
    ple.enabled = 1u;
    ple.norm_key_addr = rt.alloc_dram_ch0(5120u);
    ple.norm_query_addr = rt.alloc_dram_ch0(5120u);
    ple.norm_conv_addr = rt.alloc_dram_ch0(5120u);
    ple.conv_w_addr = rt.alloc_dram_ch0(20480u);
    ple.conv_hist_addr = rt.alloc_dram_ch0(max_batch * 46080u);
    ple.ple_ckpt_addr = rt.alloc_dram_ch0(4u * 46080u);

    const auto *nk = (const uint16_t *)ttq.data(ttq.require(p + "norm_key.weight"));
    const auto *nq = (const uint16_t *)ttq.data(ttq.require(p + "norm_query.weight"));
    const auto *ncv = (const uint16_t *)ttq.data(ttq.require(p + "norm_conv.weight"));
    const auto *cw = (const uint16_t *)ttq.data(ttq.require(p + "conv1d.weight"));
    std::vector<uint8_t> z_hist(max_batch * 46080u, 0u);
    for (size_t c = 0; c < nc; ++c) {
        rt.session().write_dram(c, 0u, ple.norm_key_addr, nk + c * TT_Q38_DIM, 5120u);
        rt.session().write_dram(c, 0u, ple.norm_query_addr, nq + c * TT_Q38_DIM, 5120u);
        rt.session().write_dram(c, 0u, ple.norm_conv_addr, ncv + c * TT_Q38_DIM, 5120u);
        rt.session().write_dram(c, 0u, ple.conv_w_addr, cw + c * TT_Q38_DIM * 4u, 20480u);
        rt.session().write_dram(c, 0u, ple.conv_hist_addr, z_hist.data(), z_hist.size());
    }
    const auto *kp = (const uint8_t *)ttq.data(ttq.require(p + "key_proj.weight"));
    const auto *vp = (const uint8_t *)ttq.data(ttq.require(p + "value_proj.weight"));
    std::vector<const uint8_t *> kp_p(nc), vp_p(nc, vp);
    for (size_t c = 0; c < nc; ++c) {
        kp_p[c] = kp + c * 160u * TT_Q38_DIM * 17u;
    }
    ple.key_proj = rt.upload_mat_strips(TT_Q38_DIM, 160u, TT_Q38_WFMT_BFP8, kp_p);
    ple.value_proj = rt.upload_mat_strips(TT_Q38_DIM, 160u, TT_Q38_WFMT_BFP8, vp_p);
    return ple;
}

} // namespace q38wt
