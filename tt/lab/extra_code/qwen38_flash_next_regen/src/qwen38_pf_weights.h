// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Single-Copy TTQ Weight Uploader for Track 3 Prefill (`src/qwen38_pf_weights.h`):
// - Zero-dequantization `memcpy` BFP8/BFP4 16-row strip -> 64-row `trisc_mm` block repacking (~1.55 GiB/chip dense!)
// - NEVER duplicates the 17.0 GB/chip BFP4 routed experts, embeddings, LM head, RoPE, or GDN/QSA/PLE state buffers!
// - Shares exact Track 1/2 GDDR6 layouts so prefill -> Track 1 / Track 2 MTP-4 handoff requires ZERO state copy!
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "qwen38_math.h"
#include "qwen38_pf_rt.h"
#include "qwen38_weights.h"
#include "requant.h"

namespace q38pf_wt {

// Zero-dequantization `memcpy` converter: `n_strips` (padded to multiple of 4 -> `n_blocks = ceil(n_strips/4)`)
// of BFP8 (`cols*17 B`) or BFP4 (`cols*9 B`) 16-row TTQ strips -> `trisc_mm` 64-row channel-striped blocks!
// `strip_ptrs[c][s]` points to strip `s` (or `nullptr` for zero-padded rows) of chip `c` (`cols` multiple of `sf*16`).
inline uint32_t upload_mm64_from_strips(q38pf_rt::Qwen38PfRuntime &rt,
                                        const std::vector<std::vector<const uint8_t *>> &strip_ptrs, uint32_t cols,
                                        uint32_t sf, uint32_t mm_wfmt, uint32_t col_tile_off = 0u) {
    const size_t nc = rt.num_chips();
    const uint32_t n_strips = uint32_t(strip_ptrs[0].size());
    const uint32_t n_blocks = (n_strips + 3u) >> 2;
    const uint32_t k_faces = cols >> 4;
    const uint32_t k_steps = k_faces / sf;
    const bool is_bfp4 = (mm_wfmt == TT_MM_FMT_BFP4);
    const uint32_t tile_dat_b = is_bfp4 ? 128u : 256u;
    const uint32_t w_bb = sf * (is_bfp4 ? 576u : 1088u); // 4 faces x sf tiles!
    const uint32_t exp_b = 4u * sf * 16u;
    const uint32_t per_ch_nb = (n_blocks + 7u) >> 3;
    const uint32_t dram_addr = rt.alloc_dram_all_ch(per_ch_nb * k_steps * w_bb);

    std::vector<uint8_t> ch_buf(size_t(per_ch_nb) * k_steps * w_bb, 0u);
    const uint32_t src_bytes_per_col = is_bfp4 ? 9u : 17u;
    for (size_t c = 0; c < nc; ++c) {
        const auto &sp_c = strip_ptrs[c];
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(ch_buf.begin(), ch_buf.end(), 0u);
            for (uint32_t nb = ch; nb < n_blocks; nb += 8u) {
                const uint32_t cb = nb >> 3;
                for (uint32_t ks = 0u; ks < k_steps; ++ks) {
                    uint8_t *blk = ch_buf.data() + (size_t(cb) * k_steps + ks) * w_bb;
                    uint8_t *dst_e = blk;
                    uint8_t *dst_d = blk + exp_b;
                    for (uint32_t f = 0u; f < sf; ++f) {
                        const uint32_t kt = col_tile_off + ks * sf + f;
                        const uint32_t chunk_k0 = (kt >> 7) << 7; // 128 tiles = 2048 cols per TTQ chunk!
                        const uint32_t lt = kt & 127u;
                        const uint32_t src_cols_tot = (col_tile_off << 4) + cols;
                        const uint32_t ct = std::min(128u, (src_cols_tot >> 4) - chunk_k0);
                        const size_t ck_off = size_t(chunk_k0 << 4) * src_bytes_per_col;
                        for (uint32_t fc = 0u; fc < 4u; ++fc) {
                            const uint32_t s = nb * 4u + fc;
                            if (s >= n_strips || sp_c[s] == nullptr)
                                continue;
                            const uint8_t *ck = sp_c[s] + ck_off;
                            const uint32_t t_idx = f * 4u + fc;
                            std::memcpy(dst_e + t_idx * 16u, ck + lt * 16u, 16u);
                            std::memcpy(dst_d + t_idx * tile_dat_b, ck + ct * 16u + lt * tile_dat_b, tile_dat_b);
                        }
                    }
                }
            }
            rt.session().write_dram(c, ch, dram_addr, ch_buf.data(), ch_buf.size());
        }
    }
    return dram_addr;
}

// Replicated 64-row MM upload (same `strip_ptrs` uploaded to all chips!).
inline uint32_t upload_mm64_replicated(q38pf_rt::Qwen38PfRuntime &rt, const std::vector<const uint8_t *> &strips,
                                       uint32_t cols, uint32_t sf, uint32_t mm_wfmt) {
    std::vector<std::vector<const uint8_t *>> all_c(rt.num_chips(), strips);
    return upload_mm64_from_strips(rt, all_c, cols, sf, mm_wfmt, 0u);
}

// Upload `gn`-grouped BFP8 `W_down` (`ch = gn & 7, slot = gn >> 3`: `[nb][16 K-faces = 4s*4fc]`) for Fused In-L1 GR!
inline uint32_t upload_gr_fused_dn(q38pf_rt::Qwen38PfRuntime &rt, const std::vector<const uint8_t *> &dn_s,
                                   uint32_t nb) {
    const size_t nc = rt.num_chips();
    constexpr uint32_t kSf = 16u, kWbb = kSf * 1088u, kExpB = 4u * kSf * 16u;
    const uint32_t gn_b = nb * kWbb;
    const uint32_t addr = rt.alloc_dram_all_ch(5u * gn_b);
    std::vector<uint8_t> ch_buf(5u * gn_b, 0u);
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        std::fill(ch_buf.begin(), ch_buf.end(), 0u);
        for (uint32_t gn = ch; gn < 40u; gn += 8u) {
            for (uint32_t j = 0u; j < nb; ++j) {
                uint8_t *blk = ch_buf.data() + size_t(gn >> 3) * gn_b + size_t(j) * kWbb;
                uint8_t *de = blk, *dd = blk + kExpB;
                for (uint32_t s = 0u; s < 4u; ++s)
                    for (uint32_t fc_k = 0u; fc_k < 4u; ++fc_k) {
                        const uint32_t f = s * 4u + fc_k, kt = s * 160u + gn * 4u + fc_k;
                        const uint32_t ck0 = (kt >> 7) << 7, lt = kt & 127u;
                        const uint32_t ct = std::min(128u, 640u - ck0);
                        const size_t ck_off = size_t(ck0 << 4) * 17u;
                        for (uint32_t fc_n = 0u; fc_n < 4u; ++fc_n) {
                            const uint32_t st = j * 4u + fc_n;
                            if (st >= dn_s.size() || dn_s[st] == nullptr) continue;
                            const uint8_t *ck = dn_s[st] + ck_off;
                            const uint32_t ti = f * 4u + fc_n;
                            std::memcpy(de + ti * 16u, ck + lt * 16u, 16u);
                            std::memcpy(dd + ti * 256u, ck + ct * 16u + lt * 256u, 256u);
                        }
                    }
            }
        }
        for (size_t c = 0; c < nc; ++c)
            rt.session().write_dram(c, ch, addr, ch_buf.data(), ch_buf.size());
    }
    return addr;
}

// Upload `gn`-grouped BFP8 `W_up` (`ch = gn & 7, slot = gn >> 3`: `[4 streams][20 K-faces] = 87,040 B`) for Fused GR!
inline uint32_t upload_gr_fused_up(q38pf_rt::Qwen38PfRuntime &rt, const std::vector<const uint8_t *> &up_s) {
    const size_t nc = rt.num_chips();
    constexpr uint32_t kSf = 20u, kWbb = kSf * 1088u, kExpB = 4u * kSf * 16u, kGnB = 4u * kWbb;
    const uint32_t addr = rt.alloc_dram_all_ch(5u * kGnB);
    std::vector<uint8_t> ch_buf(5u * kGnB, 0u);
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        std::fill(ch_buf.begin(), ch_buf.end(), 0u);
        for (uint32_t gn = ch; gn < 40u; gn += 8u) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint8_t *blk = ch_buf.data() + size_t(gn >> 3) * kGnB + size_t(s) * kWbb;
                uint8_t *de = blk, *dd = blk + kExpB;
                for (uint32_t f = 0u; f < kSf; ++f) {
                    for (uint32_t fc_n = 0u; fc_n < 4u; ++fc_n) {
                        const uint8_t *ck = up_s[(s * 40u + gn) * 4u + fc_n];
                        const uint32_t ti = f * 4u + fc_n;
                        std::memcpy(de + ti * 16u, ck + f * 16u, 16u);
                        std::memcpy(dd + ti * 256u, ck + kSf * 16u + f * 256u, 256u);
                    }
                }
            }
        }
        for (size_t c = 0; c < nc; ++c)
            rt.session().write_dram(c, ch, addr, ch_buf.data(), ch_buf.size());
    }
    return addr;
}

// Upload GR `hc_norm` (single-copy on DRAM ch 0..3) + replicated 64-row BFP8 `down` & `up` for sequence-sharded GR!
inline PfGrDesc upload_pf_gr(q38pf_rt::Qwen38PfRuntime &rt, const TtqFile &ttq, const std::string &prefix,
                             bool has_inject, uint32_t shared_hc_norm_addr = 0u, bool fused = false) {
    PfGrDesc gr{};
    const size_t nc = rt.num_chips();
    const auto *hc = (const uint16_t *)ttq.data(ttq.require(prefix + "hc_norm.weight"));
    const auto *dn = (const uint8_t *)ttq.data(ttq.require(prefix + "input_mix_weight_down.weight"));
    const auto *up = (const uint8_t *)ttq.data(ttq.require(prefix + "input_mix_weight_up.weight"));

    if (shared_hc_norm_addr != 0u) {
        gr.hc_norm_addr = shared_hc_norm_addr;
    } else {
        gr.hc_norm_addr = rt.alloc_dram_all_ch(TT_Q38_DIM * sizeof(uint16_t));
        for (uint32_t s = 0u; s < 4u; ++s)
            for (size_t c = 0; c < nc; ++c)
                rt.session().write_dram(c, s, gr.hc_norm_addr, hc + s * TT_Q38_DIM, TT_Q38_DIM * sizeof(uint16_t));
    }

    // `down_proj` [20 strips] + optional `inject` [4 rows packed as strip 20] -> 6 or 5 N-blocks!
    std::vector<uint8_t> inj_strip;
    if (has_inject) {
        const auto *ij = (const uint16_t *)ttq.data(ttq.require(prefix + "block_inject_weight.weight"));
        std::vector<float> ijf(16u * 10240u, 0.0f);
        for (uint32_t s = 0u; s < 4u; ++s)
            for (uint32_t k = 0u; k < 10240u; ++k)
                ijf[s * 10240u + k] = q38_bf16_to_f32(ij[s * 10240u + k]);
        inj_strip.resize(10240u * 17u);
        pack_bfp8_qstrip(ijf.data(), 10240u, inj_strip.data());
    }
    const uint32_t nb = has_inject ? 6u : 5u;
    gr.down_n_blocks = nb | (fused ? 0x100u : 0u);
    std::vector<const uint8_t *> dn_s(nb * 4u, nullptr);
    for (uint32_t s = 0u; s < 20u; ++s)
        dn_s[s] = dn + size_t(s) * 10240u * 17u;
    if (has_inject)
        dn_s[20] = inj_strip.data();
    std::vector<const uint8_t *> up_s(640u);
    for (uint32_t s = 0u; s < 640u; ++s)
        up_s[s] = up + size_t(s) * 320u * 17u;

    gr.down_mm_addr = upload_mm64_replicated(rt, dn_s, 10240u, 40u, TT_MM_FMT_BFP8);
    if (fused) {
        gr.up_mm_addr = upload_gr_fused_up(rt, up_s);
    } else {
        gr.up_mm_addr = upload_mm64_replicated(rt, up_s, 320u, 20u, TT_MM_FMT_BFP8);
    }
    return gr;
}

// Upload GDN layer: 64-row `proj` (65 N-blks) + column-sharded `out` (40 N-blks, K=1536) + single-copy params & states!
inline void upload_pf_gdn(q38pf_rt::Qwen38PfRuntime &rt, const TtqFile &ttq, const std::string &prefix,
                          PfLayerDesc &ld, bool alloc_shared_states = true) {
    const size_t nc = rt.num_chips();
    constexpr uint32_t kSb = TT_Q38_DIM * 17u;
    const auto *qkv_b = (const uint8_t *)ttq.data(ttq.require(prefix + "linear_attn.in_proj_qkv.weight"));
    const auto *z_b = (const uint8_t *)ttq.data(ttq.require(prefix + "linear_attn.in_proj_z.weight"));
    const auto *a_b = (const uint8_t *)ttq.data(ttq.require(prefix + "linear_attn.in_proj_a.weight"));
    const auto *b_b = (const uint8_t *)ttq.data(ttq.require(prefix + "linear_attn.in_proj_b.weight"));
    const auto *o_b = (const uint8_t *)ttq.data(ttq.require(prefix + "linear_attn.out_proj.weight"));

    std::vector<std::vector<uint8_t>> ab_pk(nc, std::vector<uint8_t>(2u * kSb));
    std::vector<std::vector<const uint8_t *>> proj_p(nc, std::vector<const uint8_t *>(260u, nullptr));
    std::vector<float> blk_a(16u * TT_Q38_DIM), blk_b(16u * TT_Q38_DIM);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t s = 0u; s < 32u; ++s) {
            proj_p[c][0u + s] = qkv_b + size_t(c * 32u + s) * kSb;
            proj_p[c][32u + s] = qkv_b + size_t(128u + c * 32u + s) * kSb;
        }
        for (uint32_t s = 0u; s < 96u; ++s) {
            proj_p[c][64u + s] = qkv_b + size_t(256u + c * 96u + s) * kSb;
            proj_p[c][160u + s] = z_b + size_t(c * 96u + s) * kSb;
        }
        std::fill(blk_a.begin(), blk_a.end(), 0.0f);
        std::fill(blk_b.begin(), blk_b.end(), 0.0f);
        for (uint32_t vh = 0u; vh < 12u; ++vh) {
            const uint32_t gvh = uint32_t(c) * 12u + vh;
            q38wt::unpack_bfp8_strip_row(a_b + (gvh / 16u) * kSb, TT_Q38_DIM, gvh % 16u,
                                         blk_a.data() + vh * TT_Q38_DIM);
            q38wt::unpack_bfp8_strip_row(b_b + (gvh / 16u) * kSb, TT_Q38_DIM, gvh % 16u,
                                         blk_b.data() + vh * TT_Q38_DIM);
        }
        pack_bfp8_qstrip(blk_a.data(), TT_Q38_DIM, ab_pk[c].data());
        pack_bfp8_qstrip(blk_b.data(), TT_Q38_DIM, ab_pk[c].data() + kSb);
        proj_p[c][256] = ab_pk[c].data();
        proj_p[c][257] = ab_pk[c].data() + kSb;
    }
    ld.proj_n_blocks = 65u;
    ld.proj_mm_addr = upload_mm64_from_strips(rt, proj_p, TT_Q38_DIM, 16u, TT_MM_FMT_BFP8, 0u);

    // Column-sharded `out_proj` (`[2560, 1536]` per chip -> slice col-tiles `[c*96 .. +96]` directly via `memcpy`!)
    const uint32_t full_k_o = 6144u;
    std::vector<std::vector<uint8_t>> o_sliced(nc, std::vector<uint8_t>(160u * TT_Q38_GDN_V_DIM * 17u));
    std::vector<std::vector<const uint8_t *>> o_p(nc, std::vector<const uint8_t *>(160u));
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t s = 0u; s < 160u; ++s) {
            uint8_t *dst = o_sliced[c].data() + size_t(s) * TT_Q38_GDN_V_DIM * 17u;
            q38wt::slice_strip_cols_contig(o_b + size_t(s) * full_k_o * 17u, 384u, TT_Q38_WFMT_BFP8, uint32_t(c) * 96u,
                                           96u, dst);
            o_p[c][s] = dst;
        }
    }
    ld.out_mm_addr = upload_mm64_from_strips(rt, o_p, TT_Q38_GDN_V_DIM, 16u, TT_MM_FMT_BFP8, 0u);

    if (alloc_shared_states) {
        const auto &ral = ttq.require(prefix + "linear_attn.A_log");
        const auto &rdb = ttq.require(prefix + "linear_attn.dt_bias");
        const auto &rnw = ttq.require(prefix + "linear_attn.norm.weight");
        const auto *cw_full = (const uint16_t *)ttq.data(ttq.require(prefix + "linear_attn.conv1d.weight"));
        ld.param0_addr = rt.alloc_dram_ch0(384u);
        ld.gdn_conv_w_addr = rt.alloc_dram_all_ch(20u * 128u);
        ld.state_addr = rt.alloc_dram_all_ch(TT_Q38_GDN_V_HEADS * 8192u);
        ld.aux_state_addr = rt.alloc_dram_all_ch(20u * 192u);
        uint16_t nw_bf16[128]{};
        q38wt::read_ttq_bf16_slice(ttq, rnw, 0u, 128u, nw_bf16);
        std::vector<uint8_t> z_st(TT_Q38_GDN_V_HEADS * 8192u, 0u), z_h(20u * 192u, 0u), cwb(20u * 128u, 0u);
        std::vector<uint16_t> cwc(TT_Q38_GDN_QKV_DIM * 4u);
        for (size_t c = 0; c < nc; ++c) {
            uint8_t p0[384]{};
            float al[12], db[12];
            q38wt::read_ttq_f32_slice(ttq, ral, c * 12u, 12u, al);
            q38wt::read_ttq_f32_slice(ttq, rdb, c * 12u, 12u, db);
            std::memcpy(p0, al, 48u);
            std::memcpy(p0 + 48u, db, 48u);
            std::memcpy(p0 + 96u, nw_bf16, 256u);
            rt.session().write_dram(c, 0u, ld.param0_addr, p0, 384u);
            std::memcpy(cwc.data() + 0u * 4u, cw_full + (c * 512u) * 4u, 512u * 8u);
            std::memcpy(cwc.data() + 512u * 4u, cw_full + (2048u + c * 512u) * 4u, 512u * 8u);
            std::memcpy(cwc.data() + 1024u * 4u, cw_full + (4096u + c * 1536u) * 4u, 1536u * 8u);
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                for (uint32_t s = ch; s < 160u; s += 8u)
                    std::memcpy(cwb.data() + (s >> 3) * 128u, cwc.data() + s * 64u, 128u);
                rt.session().write_dram(c, ch, ld.gdn_conv_w_addr, cwb.data(), cwb.size());
                rt.session().write_dram(c, ch, ld.state_addr, z_st.data(), z_st.size());
                rt.session().write_dram(c, ch, ld.aux_state_addr, z_h.data(), z_h.size());
            }
        }
    }
}

// Upload QSA layer: 64-row `proj` (66 N-blks) + column-sharded `o_proj` (40 N-blks, K=1536) + single-copy KV/idx_k!
inline void upload_pf_qsa(q38pf_rt::Qwen38PfRuntime &rt, const TtqFile &ttq, const std::string &prefix,
                          uint32_t max_seq_len, PfLayerDesc &ld, bool alloc_shared_states = true,
                          bool kv_only = false) {
    const size_t nc = rt.num_chips();
    constexpr uint32_t kSb = TT_Q38_DIM * 17u;
    const auto *q_b = (const uint8_t *)ttq.data(ttq.require(prefix + "self_attn.q_proj.weight"));
    const auto *k_b = (const uint8_t *)ttq.data(ttq.require(prefix + "self_attn.k_proj.weight"));
    const auto *v_b = (const uint8_t *)ttq.data(ttq.require(prefix + "self_attn.v_proj.weight"));
    const auto *iqk_b = (const uint8_t *)ttq.data(ttq.require(prefix + "self_attn.indexer.index_qk_proj.weight"));
    const auto *o_b = (const uint8_t *)ttq.data(ttq.require(prefix + "self_attn.o_proj.weight"));

    std::vector<std::vector<const uint8_t *>> proj_p(nc, std::vector<const uint8_t *>(kv_only ? 40u : 264u, nullptr));
    for (size_t c = 0; c < nc; ++c) {
        const uint32_t kvh = (c < 2u) ? 0u : 1u;
        if (kv_only) {
            for (uint32_t s = 0u; s < 16u; ++s) {
                proj_p[c][0u + s] = k_b + size_t(kvh * 16u + s) * kSb;
                proj_p[c][16u + s] = v_b + size_t(kvh * 16u + s) * kSb;
            }
            for (uint32_t s = 0u; s < 8u; ++s)
                proj_p[c][32u + s] = iqk_b + size_t(32u + s) * kSb;
        } else {
            for (uint32_t lh = 0u; lh < 6u; ++lh) {
                const uint32_t gh = uint32_t(c) * 6u + lh;
                for (uint32_t s = 0u; s < 16u; ++s) {
                    proj_p[c][lh * 16u + s] = q_b + size_t(gh * 32u + s) * kSb;
                    proj_p[c][96u + lh * 16u + s] = q_b + size_t(gh * 32u + 16u + s) * kSb;
                }
            }
            for (uint32_t s = 0u; s < 16u; ++s) {
                proj_p[c][192u + s] = k_b + size_t(kvh * 16u + s) * kSb;
                proj_p[c][208u + s] = v_b + size_t(kvh * 16u + s) * kSb;
            }
            for (uint32_t s = 0u; s < 40u; ++s)
                proj_p[c][224u + s] = iqk_b + size_t(s) * kSb;
        }
    }
    ld.is_qsa = 1u;
    ld.proj_n_blocks = kv_only ? 10u : 66u;
    ld.proj_mm_addr = upload_mm64_from_strips(rt, proj_p, TT_Q38_DIM, 16u, TT_MM_FMT_BFP8, 0u);

    if (!kv_only) {
        std::vector<std::vector<uint8_t>> o_sliced(nc, std::vector<uint8_t>(160u * TT_Q38_QSA_Q_DIM * 17u));
        std::vector<std::vector<const uint8_t *>> o_p(nc, std::vector<const uint8_t *>(160u));
        for (size_t c = 0; c < nc; ++c) {
            for (uint32_t s = 0u; s < 160u; ++s) {
                uint8_t *dst = o_sliced[c].data() + size_t(s) * TT_Q38_QSA_Q_DIM * 17u;
                q38wt::slice_strip_cols_contig(o_b + size_t(s) * 6144u * 17u, 384u, TT_Q38_WFMT_BFP8, uint32_t(c) * 96u,
                                               96u, dst);
                o_p[c][s] = dst;
            }
        }
        ld.out_mm_addr = upload_mm64_from_strips(rt, o_p, TT_Q38_QSA_Q_DIM, 16u, TT_MM_FMT_BFP8, 0u);
    } else {
        ld.out_mm_addr = 0u;
    }

    if (alloc_shared_states) {
        uint8_t p0[1536]{};
        std::memcpy(p0, ttq.data(ttq.require(prefix + "self_attn.q_norm.weight")), 512u);
        std::memcpy(p0 + 512u, ttq.data(ttq.require(prefix + "self_attn.k_norm.weight")), 512u);
        std::memcpy(p0 + 1024u, ttq.data(ttq.require(prefix + "self_attn.indexer.q_layernorm.weight")), 256u);
        std::memcpy(p0 + 1280u, ttq.data(ttq.require(prefix + "self_attn.indexer.k_layernorm.weight")), 256u);
        ld.param0_addr = rt.alloc_dram_ch0(1536u);
        ld.aux_state_addr = rt.alloc_dram_all_ch(10240u);
        const uint32_t max_blocks = (max_seq_len + 3u) / 4u;
        const uint32_t blks_per_ch = (((max_blocks + 7u) / 8u) + 15u) & ~15u;
        ld.state_addr = rt.alloc_dram_all_ch(blks_per_ch * TT_Q38_KV_BFP8_BLK_BYTES);
        ld.idx_k_addr = rt.alloc_dram_all_ch(blks_per_ch * 256u);
        std::vector<uint8_t> z_tail(10240u, 0u), z_ik(blks_per_ch * 256u, 0u);
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_dram(c, 0u, ld.param0_addr, p0, 1536u);
            rt.session().write_dram(c, 0u, ld.aux_state_addr, z_tail.data(), z_tail.size());
            for (uint32_t ch = 0u; ch < 8u; ++ch)
                rt.session().write_dram(c, ch, ld.idx_k_addr, z_ik.data(), z_ik.size());
        }
    }
}

} // namespace q38pf_wt
