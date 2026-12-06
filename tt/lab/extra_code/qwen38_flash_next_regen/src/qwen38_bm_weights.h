// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Single-copy GDDR6 weight uploaders for Track 2 `brisc_qwen38_batch_mtp` (GR, GDN, QSA, MoE, PLE, Global/MTP).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "qwen38_bm_fw.h"
#include "qwen38_bm_rt.h"
#include "qwen38_math.h"
#include "qwen38_weights.h"
#include "requant.h"

namespace q38bm_wt {

inline BmGrDesc upload_bm_gr_raw(q38bm_rt::Qwen38BmRuntime &rt, const uint16_t *hc_norm_bf16,
                                 const uint8_t *down_strips_bfp8, const uint16_t *inject_bf16,
                                 const uint8_t *up_strips_bfp8) {
    const size_t nc = rt.num_chips();
    BmGrDesc gr{};
    gr.down_strips = inject_bf16 ? 21u : 20u;

    gr.hc_norm_addr = rt.alloc_dram_all_ch(TT_Q38_DIM * sizeof(uint16_t));
    for (uint32_t s = 0u; s < 4u; ++s) {
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_dram(c, s, gr.hc_norm_addr, hc_norm_bf16 + s * TT_Q38_DIM,
                                    TT_Q38_DIM * sizeof(uint16_t));
        }
    }

    constexpr uint32_t kPartBytes = 2048u * 17u;
    std::vector<uint8_t> inj_strip;
    if (inject_bf16) {
        std::vector<float> inj_f32(16u * 10240u, 0.0f);
        for (uint32_t s = 0u; s < 4u; ++s) {
            for (uint32_t k = 0u; k < 10240u; ++k) {
                inj_f32[s * 10240u + k] = q38_bf16_to_f32(inject_bf16[s * 10240u + k]);
            }
        }
        inj_strip.resize(10240u * 17u);
        pack_bfp8_qstrip(inj_f32.data(), 10240u, inj_strip.data());
    }
    const uint32_t max_scnt = (gr.down_strips + uint32_t(nc) - 1u) / uint32_t(nc);
    const uint32_t parts_per_ch = (max_scnt * 5u + 7u) / 8u;
    gr.down_dram_addr = rt.alloc_dram_all_ch(parts_per_ch * kPartBytes);

    std::vector<uint8_t> ch_buf(parts_per_ch * kPartBytes, 0u);
    for (size_t c = 0; c < nc; ++c) {
        const uint32_t first_s = (gr.down_strips * uint32_t(c)) / uint32_t(nc);
        const uint32_t end_s = (gr.down_strips * uint32_t(c + 1u)) / uint32_t(nc);
        const uint32_t s_cnt = end_s - first_s;
        const uint32_t total_t = s_cnt * 5u;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(ch_buf.begin(), ch_buf.end(), 0u);
            for (uint32_t t = ch; t < total_t; t += 8u) {
                const uint32_t part = t / s_cnt;
                const uint32_t ls = t - part * s_cnt;
                const uint32_t gs = first_s + ls;
                const uint8_t *src = (gs < 20u) ? (down_strips_bfp8 + size_t(gs) * 10240u * 17u) : inj_strip.data();
                std::memcpy(ch_buf.data() + size_t(t >> 3) * kPartBytes, src + size_t(part) * kPartBytes, kPartBytes);
            }
            rt.session().write_dram(c, ch, gr.down_dram_addr, ch_buf.data(), ch_buf.size());
        }
    }

    constexpr uint32_t kUpStripBytes = 320u * 17u;
    constexpr uint32_t kUpBlkBytes = 4u * kUpStripBytes;
    const uint32_t blocks = 160u / uint32_t(nc);
    const uint32_t blks_per_ch = (blocks + 7u) / 8u;
    gr.up_dram_addr = rt.alloc_dram_all_ch(blks_per_ch * kUpBlkBytes);

    std::vector<uint8_t> up_buf(blks_per_ch * kUpBlkBytes, 0u);
    for (size_t c = 0; c < nc; ++c) {
        const uint32_t blk0 = uint32_t(c) * blocks;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(up_buf.begin(), up_buf.end(), 0u);
            for (uint32_t b = ch; b < blocks; b += 8u) {
                uint8_t *dst = up_buf.data() + size_t(b >> 3) * kUpBlkBytes;
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t src_s = s * 160u + (blk0 + b);
                    std::memcpy(dst + size_t(s) * kUpStripBytes, up_strips_bfp8 + size_t(src_s) * kUpStripBytes,
                                kUpStripBytes);
                }
            }
            rt.session().write_dram(c, ch, gr.up_dram_addr, up_buf.data(), up_buf.size());
        }
    }
    return gr;
}

// Helper: slice out_proj BFP8 [160][out_k * 17] into 40 blocks/chip x 2 K-halves.
// On 4 chips, each half (192 tiles) is stored as TWO contiguous 96-tile chunks for zero-repack 2-segment mvmul!
inline uint32_t upload_bm_out_proj(q38bm_rt::Qwen38BmRuntime &rt, const uint8_t *out_full_bfp8, uint32_t out_k) {
    const size_t nc = rt.num_chips();
    const uint32_t blocks = 160u / uint32_t(nc);
    const uint32_t half_k = out_k / 2u;
    const uint32_t half_bytes = half_k * 17u;
    const uint32_t out_tasks = blocks * 2u;
    const uint32_t out_per_ch = (out_tasks + 7u) / 8u;
    const uint32_t addr = rt.alloc_dram_all_ch(out_per_ch * half_bytes);
    std::vector<uint8_t> obuf(out_per_ch * half_bytes, 0u);
    std::vector<uint8_t> sliced(half_bytes);
    for (size_t c = 0; c < nc; ++c) {
        const uint32_t blk0 = uint32_t(c) * blocks;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(obuf.begin(), obuf.end(), 0u);
            for (uint32_t t = ch; t < out_tasks; t += 8u) {
                const uint32_t blk = t >> 1;
                const uint32_t half = t & 1u;
                const uint8_t *src = out_full_bfp8 + size_t(blk0 + blk) * out_k * 17u;
                if (nc == 4u) {
                    const uint32_t seg_t = half_k / 32u; // 96 tiles
                    const uint32_t seg_b = seg_t * 272u;
                    q38wt::slice_strip_cols_contig(src, out_k / 16u, TT_Q38_WFMT_BFP8, half * (2u * seg_t), seg_t,
                                                   sliced.data());
                    q38wt::slice_strip_cols_contig(src, out_k / 16u, TT_Q38_WFMT_BFP8, half * (2u * seg_t) + seg_t,
                                                   seg_t, sliced.data() + seg_b);
                } else {
                    q38wt::slice_strip_cols_contig(src, out_k / 16u, TT_Q38_WFMT_BFP8, half * (half_k / 16u),
                                                   half_k / 16u, sliced.data());
                }
                std::memcpy(obuf.data() + size_t(t >> 3) * half_bytes, sliced.data(), half_bytes);
            }
            rt.session().write_dram(c, ch, addr, obuf.data(), obuf.size());
        }
    }
    return addr;
}

inline void upload_bm_gdn_raw(q38bm_rt::Qwen38BmRuntime &rt, const std::vector<const uint8_t *> &proj_c,
                              const uint8_t *out_full_bfp8, const std::vector<const uint16_t *> &conv_w_c,
                              const std::vector<const uint8_t *> &param0_c, uint32_t max_batch, bool alloc_ckpt,
                              BmLayerDesc &ld) {
    const size_t nc = rt.num_chips();
    constexpr uint32_t kProjSb = TT_Q38_DIM * 17u;
    ld.proj_strips = 258u;
    const uint32_t proj_per_ch = (258u + 7u) / 8u;
    ld.proj_dram_addr = rt.alloc_dram_all_ch(proj_per_ch * kProjSb);
    std::vector<uint8_t> ch_buf(proj_per_ch * kProjSb, 0u);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(ch_buf.begin(), ch_buf.end(), 0u);
            for (uint32_t s = ch; s < 258u; s += 8u) {
                std::memcpy(ch_buf.data() + size_t(s >> 3) * kProjSb, proj_c[c] + size_t(s) * kProjSb, kProjSb);
            }
            rt.session().write_dram(c, ch, ld.proj_dram_addr, ch_buf.data(), ch_buf.size());
        }
    }
    ld.out_dram_addr = upload_bm_out_proj(rt, out_full_bfp8, uint32_t(nc) * TT_Q38_GDN_V_DIM);

    ld.param0_addr = rt.alloc_dram_ch0(384u);
    ld.gdn_conv_w_addr = rt.alloc_dram_all_ch(20u * 128u);
    ld.state_slot_stride = TT_Q38_GDN_V_HEADS * 8192u; // 98,304 B/slot/ch
    ld.aux_slot_stride = 20u * 192u;                   // 3,840 B/slot/ch (exact 64B aligned!)
    ld.state_addr = rt.alloc_dram_all_ch(max_batch * ld.state_slot_stride);
    ld.aux_state_addr = rt.alloc_dram_all_ch(max_batch * ld.aux_slot_stride);
    if (alloc_ckpt) {
        ld.state_ckpt_addr = rt.alloc_dram_all_ch(max_batch * 4u * ld.state_slot_stride);
        ld.aux_ckpt_addr = rt.alloc_dram_all_ch(max_batch * 4u * ld.aux_slot_stride);
    }
    std::vector<uint8_t> cw_buf(20u * 128u, 0u);
    std::vector<uint8_t> z_st(max_batch * ld.state_slot_stride, 0u);
    std::vector<uint8_t> z_aux(max_batch * ld.aux_slot_stride, 0u);
    for (size_t c = 0; c < nc; ++c) {
        rt.session().write_dram(c, 0u, ld.param0_addr, param0_c[c], 384u);
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(cw_buf.begin(), cw_buf.end(), 0u);
            for (uint32_t s = ch; s < 160u; s += 8u) {
                std::memcpy(cw_buf.data() + size_t(s >> 3) * 128u, conv_w_c[c] + size_t(s) * 16u * 4u, 128u);
            }
            rt.session().write_dram(c, ch, ld.gdn_conv_w_addr, cw_buf.data(), cw_buf.size());
            rt.session().write_dram(c, ch, ld.state_addr, z_st.data(), z_st.size());
            rt.session().write_dram(c, ch, ld.aux_state_addr, z_aux.data(), z_aux.size());
        }
    }
}

inline void alloc_ttsim_gr_backing(q38bm_rt::Qwen38BmRuntime &rt, BmGlobalDesc &gd) {
    if (rt.num_leads() < 8u) {
        gd.ttsim_hres_addr = rt.alloc_dram_all_ch(TT_BM_MAX_GROUPS * 2u * 40960u);
        gd.ttsim_norm_addr = rt.alloc_dram_all_ch(TT_BM_MAX_GROUPS * 2u * 20480u);
    }
}

} // namespace q38bm_wt
