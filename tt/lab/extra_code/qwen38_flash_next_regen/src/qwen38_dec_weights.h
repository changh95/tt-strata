// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Weight placement & load-time compression helpers for Track 1 `brisc_qwen38_decode`.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "qwen38_dec_fw.h"
#include "qwen38_dec_rt.h"
#include "qwen38_math.h"
#include "qwen38_weights.h"
#include "requant.h"

namespace q38dec_wt {

// Upload a Gated Residual block into Track 1 decode DRAM layout:
// - hc_norm_bf16: [4][2560] BF16 -> pre-added FP32 (1+w) stored on DRAM ch s (s=0..3)
// - down_strips_bfp8: [20][10240*17] BFP8 (chunked in 2048-col chunks)
// - inject_bf16: [4][10240] BF16 (nullptr for terminal GR) -> packed as strip 20
// - up_strips_bfp8: [4*160][320*17] BFP8 (ordered as stream s * 160 + block b)
inline DecGrDesc upload_dec_gr_raw(q38dec_rt::Qwen38DecRuntime &rt, const uint16_t *hc_norm_bf16,
                                   const uint8_t *down_strips_bfp8, const uint16_t *inject_bf16,
                                   const uint8_t *up_strips_bfp8) {
    const size_t nc = rt.num_chips();
    DecGrDesc gr{};
    gr.down_strips = inject_bf16 ? 21u : 20u;

    // 1. hc_norm BF16 on DRAM ch 0..3 (5120 B/stream; 1+w applied in SFPU -> fits 100% L1-resident on Leads 0..7!).
    gr.hc_norm_addr = rt.alloc_dram_all_ch(TT_Q38_DIM * sizeof(uint16_t));
    for (uint32_t s = 0u; s < 4u; ++s) {
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_dram(c, s, gr.hc_norm_addr, hc_norm_bf16 + s * TT_Q38_DIM,
                                    TT_Q38_DIM * sizeof(uint16_t));
        }
    }

    // 2. down_proj + optional inject strip 20, 5 K-parts of K=2048 BFP8 (34,816 B/part),
    //    sharded by strip across chips, striped across 8 channels by task index t = part * s_cnt + ls!
    constexpr uint32_t kPartBytes = 2048u * 17u; // 34,816 B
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
    const uint32_t max_tasks = max_scnt * 5u;
    const uint32_t parts_per_ch = (max_tasks + 7u) / 8u;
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
                const uint8_t *src_strip =
                    (gs < 20u) ? (down_strips_bfp8 + size_t(gs) * 10240u * 17u) : inj_strip.data();
                // 10240-col BFP8 strip is ALREADY chunked into 5 contiguous 2048-col (34,816 B) chunks!
                std::memcpy(ch_buf.data() + size_t(t >> 3) * kPartBytes, src_strip + size_t(part) * kPartBytes,
                            kPartBytes);
            }
            rt.session().write_dram(c, ch, gr.down_dram_addr, ch_buf.data(), ch_buf.size());
        }
    }

    // 3. up_proj: 160 column blocks -> blocks = 160 / nc per chip, each block packs 4 streams x 5440 B = 21,760 B
    //    contiguously in DRAM ch = b & 7!
    constexpr uint32_t kUpStripBytes = 320u * 17u;       // 5,440 B
    constexpr uint32_t kUpBlkBytes = 4u * kUpStripBytes; // 21,760 B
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

inline DecGrDesc upload_dec_gr(q38dec_rt::Qwen38DecRuntime &rt, const TtqFile &ttq, const std::string &prefix,
                               bool has_inject) {
    const auto *nw = (const uint16_t *)ttq.data(ttq.require(prefix + "hc_norm.weight"));
    const auto *dw = (const uint8_t *)ttq.data(ttq.require(prefix + "input_mix_weight_down.weight"));
    const auto *iw =
        has_inject ? (const uint16_t *)ttq.data(ttq.require(prefix + "block_inject_weight.weight")) : nullptr;
    const auto *uw = (const uint8_t *)ttq.data(ttq.require(prefix + "input_mix_weight_up.weight"));
    return upload_dec_gr_raw(rt, nw, dw, iw, uw);
}

// Requantize a BF16 [total_strips*16, cols] matrix to BFP8 or BFP4 strips in host RAM (< 0.1s per layer).
inline void requant_bf16_rows(const uint16_t *src_bf16, uint32_t total_strips, uint32_t cols, uint32_t wfmt,
                              std::vector<uint8_t> &out) {
    const uint32_t raw_sb =
        (wfmt == TT_Q38_WFMT_BFP4) ? (cols * 9u) : (wfmt == TT_Q38_WFMT_BFP8 ? (cols * 17u) : (cols * 32u));
    out.resize(size_t(total_strips) * raw_sb);
    std::vector<float> fbuf(16u * cols);
    for (uint32_t s = 0u; s < total_strips; ++s) {
        const uint16_t *sp = src_bf16 + size_t(s) * 16u * cols;
        if (wfmt == TT_Q38_WFMT_BF16) {
            pack_bf16_tensix_rows(sp, cols, out.data() + size_t(s) * raw_sb);
            continue;
        }
        for (size_t i = 0; i < 16u * cols; ++i) {
            fbuf[i] = q38_bf16_to_f32(sp[i]);
        }
        if (wfmt == TT_Q38_WFMT_BFP4) {
            pack_bfp4_strip(fbuf.data(), cols, out.data() + size_t(s) * raw_sb);
        } else {
            pack_bfp8_qstrip(fbuf.data(), cols, out.data() + size_t(s) * raw_sb);
        }
    }
}

// Requantize a BFP8 qstrip matrix [total_strips][cols*17] down to BFP4 [total_strips][cols*9] in host RAM.
inline void requant_bfp8_to_bfp4(const uint8_t *src_bfp8, uint32_t total_strips, uint32_t cols,
                                 std::vector<uint8_t> &out) {
    out.resize(size_t(total_strips) * cols * 9u);
    auto run_range = [&](uint32_t s0, uint32_t s1) {
        std::vector<float> fbuf(16u * cols);
        for (uint32_t s = s0; s < s1; ++s) {
            for (uint32_t r = 0u; r < 16u; ++r) {
                q38wt::unpack_bfp8_strip_row(src_bfp8 + size_t(s) * cols * 17u, cols, r,
                                             fbuf.data() + size_t(r) * cols);
            }
            pack_bfp4_strip(fbuf.data(), cols, out.data() + size_t(s) * cols * 9u);
        }
    };
    if (total_strips >= 512u) {
        constexpr uint32_t kTh = 8u;
        std::thread th[kTh];
        std::exception_ptr exc[kTh];
        struct JoinAll {
            std::thread *arr;
            uint32_t n;
            ~JoinAll() { for (uint32_t i = 0u; i < n; ++i) if (arr[i].joinable()) arr[i].join(); }
        } jg{th, kTh};
        for (uint32_t t = 0u; t < kTh; ++t) {
            const uint32_t s0 = (total_strips * t) / kTh, s1 = (total_strips * (t + 1u)) / kTh;
            th[t] = std::thread([&, t, s0, s1]() {
                try { run_range(s0, s1); }
                catch (...) { exc[t] = std::current_exception(); }
            });
        }
        for (uint32_t t = 0u; t < kTh; ++t) if (th[t].joinable()) th[t].join();
        for (uint32_t t = 0u; t < kTh; ++t) if (exc[t]) std::rethrow_exception(exc[t]);
    } else {
        run_range(0u, total_strips);
    }
}

// Upload GDN layer into Track 1 decode DRAM layout:
// - proj_c[c]: 258 BFP8 strips (K=2560, 43520 B/strip) -> ch = s & 7
// - out_full_bfp8: [160][K_full * 17] BFP8 -> row-sharded 160/nc blocks/chip x 2 K-halves (ch = (blk*2+half) & 7)
// - conv_w_c[c]: 2560 x 4 BF16 -> 160 strips x 128 B (ch = s & 7)
// - param0_c[c]: 384 B (A_log[12 F32] + dt_bias[12 F32] + norm_w[128 BF16]) on DRAM ch 0
inline void upload_dec_gdn_raw(q38dec_rt::Qwen38DecRuntime &rt, const std::vector<const uint8_t *> &proj_c,
                               const uint8_t *out_full_bfp8, const std::vector<const uint16_t *> &conv_w_c,
                               const std::vector<const uint8_t *> &param0_c, DecLayerDesc &ld) {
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

    const uint32_t blocks = 160u / uint32_t(nc);
    const uint32_t out_k = uint32_t(nc) * TT_Q38_GDN_V_DIM; // 6144 (4ch) or 1536 (1ch)
    const uint32_t half_k = out_k / 2u;
    const uint32_t half_bytes = half_k * 17u;
    const uint32_t out_tasks = blocks * 2u;
    const uint32_t out_per_ch = (out_tasks + 7u) / 8u;
    ld.out_dram_addr = rt.alloc_dram_all_ch(out_per_ch * half_bytes);
    std::vector<uint8_t> obuf(out_per_ch * half_bytes, 0u);
    std::vector<uint8_t> sliced(half_bytes);
    for (size_t c = 0; c < nc; ++c) {
        const uint32_t blk0 = uint32_t(c) * blocks;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(obuf.begin(), obuf.end(), 0u);
            for (uint32_t t = ch; t < out_tasks; t += 8u) {
                const uint32_t blk = t >> 1;
                const uint32_t half = t & 1u;
                q38wt::slice_strip_cols_contig(out_full_bfp8 + size_t(blk0 + blk) * out_k * 17u, out_k / 16u,
                                               TT_Q38_WFMT_BFP8, half * (half_k / 16u), half_k / 16u, sliced.data());
                std::memcpy(obuf.data() + size_t(t >> 3) * half_bytes, sliced.data(), half_bytes);
            }
            rt.session().write_dram(c, ch, ld.out_dram_addr, obuf.data(), obuf.size());
        }
    }

    ld.param0_addr = rt.alloc_dram_ch0(384u);
    ld.gdn_conv_w_addr = rt.alloc_dram_all_ch(20u * 128u);
    ld.state_addr = rt.alloc_dram_all_ch(TT_Q38_GDN_V_HEADS * 8192u);
    std::vector<uint8_t> cw_buf(20u * 128u, 0u);
    std::vector<uint8_t> z_st(TT_Q38_GDN_V_HEADS * 8192u, 0u);
    for (size_t c = 0; c < nc; ++c) {
        rt.session().write_dram(c, 0u, ld.param0_addr, param0_c[c], 384u);
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(cw_buf.begin(), cw_buf.end(), 0u);
            for (uint32_t s = ch; s < 160u; s += 8u) {
                std::memcpy(cw_buf.data() + size_t(s >> 3) * 128u, conv_w_c[c] + size_t(s) * 16u * 4u, 128u);
            }
            rt.session().write_dram(c, ch, ld.gdn_conv_w_addr, cw_buf.data(), cw_buf.size());
            rt.session().write_dram(c, ch, ld.state_addr, z_st.data(), z_st.size());
        }
    }
}

// Upload QSA layer into Track 1 decode DRAM layout:
// - proj_c[c]: 264 BFP8 strips (K=2560, 43520 B/strip) -> ch = s & 7
// - out_full_bfp8: [160][K_full * 17] BFP8 -> row-sharded 160/nc blocks/chip x 2 K-halves (ch = (blk*2+half) & 7)
// - param0_1536: q_norm[256] + k_norm[256] + idx_q_norm[128] + idx_k_norm[128] BF16 on DRAM ch 0
inline void upload_dec_qsa_raw(q38dec_rt::Qwen38DecRuntime &rt, const std::vector<const uint8_t *> &proj_c,
                               const uint8_t *out_full_bfp8, const uint8_t *param0_1536, uint32_t max_seq_len,
                               bool kv_bfp4, DecLayerDesc &ld) {
    const size_t nc = rt.num_chips();
    constexpr uint32_t kProjSb = TT_Q38_DIM * 17u;
    ld.proj_strips = 264u;
    const uint32_t proj_per_ch = (264u + 7u) / 8u;
    ld.proj_dram_addr = rt.alloc_dram_all_ch(proj_per_ch * kProjSb);
    std::vector<uint8_t> ch_buf(proj_per_ch * kProjSb, 0u);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(ch_buf.begin(), ch_buf.end(), 0u);
            for (uint32_t s = ch; s < 264u; s += 8u) {
                std::memcpy(ch_buf.data() + size_t(s >> 3) * kProjSb, proj_c[c] + size_t(s) * kProjSb, kProjSb);
            }
            rt.session().write_dram(c, ch, ld.proj_dram_addr, ch_buf.data(), ch_buf.size());
        }
    }

    const uint32_t blocks = 160u / uint32_t(nc);
    const uint32_t out_k = uint32_t(nc) * TT_Q38_QSA_Q_DIM; // 6144 (4ch) or 1536 (1ch)
    const uint32_t half_k = out_k / 2u;
    const uint32_t half_bytes = half_k * 17u;
    const uint32_t out_tasks = blocks * 2u;
    const uint32_t out_per_ch = (out_tasks + 7u) / 8u;
    ld.out_dram_addr = rt.alloc_dram_all_ch(out_per_ch * half_bytes);
    std::vector<uint8_t> obuf(out_per_ch * half_bytes, 0u);
    std::vector<uint8_t> sliced(half_bytes);
    for (size_t c = 0; c < nc; ++c) {
        const uint32_t blk0 = uint32_t(c) * blocks;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(obuf.begin(), obuf.end(), 0u);
            for (uint32_t t = ch; t < out_tasks; t += 8u) {
                const uint32_t blk = t >> 1;
                const uint32_t half = t & 1u;
                q38wt::slice_strip_cols_contig(out_full_bfp8 + size_t(blk0 + blk) * out_k * 17u, out_k / 16u,
                                               TT_Q38_WFMT_BFP8, half * (half_k / 16u), half_k / 16u, sliced.data());
                std::memcpy(obuf.data() + size_t(t >> 3) * half_bytes, sliced.data(), half_bytes);
            }
            rt.session().write_dram(c, ch, ld.out_dram_addr, obuf.data(), obuf.size());
        }
    }

    ld.param0_addr = rt.alloc_dram_ch0(1536u);
    ld.aux_state_addr = rt.alloc_dram_ch0(10240u);
    const uint32_t max_blocks = (max_seq_len + 3u) / 4u;
    const uint32_t blks_per_ch = (((max_blocks + 7u) / 8u) + 15u) & ~15u;
    const uint32_t blk_bytes = kv_bfp4 ? TT_Q38_KV_BFP4_BLK_BYTES : TT_Q38_KV_BFP8_BLK_BYTES;
    ld.state_addr = rt.alloc_dram_all_ch(blks_per_ch * blk_bytes);
    const uint32_t idx_k_ch_bytes = blks_per_ch * 256u;
    ld.idx_k_addr = rt.alloc_dram_all_ch(idx_k_ch_bytes);
    std::vector<uint8_t> z_tail(10240u, 0u);
    std::vector<uint8_t> z_ik(idx_k_ch_bytes, 0u);
    // Optional TT_LAB_FILL_IDX_K=1: populate idx_k with deterministic non-zero BF16 keys for realistic
    // non-zero radix benchmarking at 32K/128K (exercises full multi-pass radix + emit + channel/root merges!).
    const bool fill_ik = (std::getenv("TT_LAB_FILL_IDX_K") && std::getenv("TT_LAB_FILL_IDX_K")[0] == '1');
    for (size_t c = 0; c < nc; ++c) {
        rt.session().write_dram(c, 0u, ld.param0_addr, param0_1536, 1536u);
        rt.session().write_dram(c, 0u, ld.aux_state_addr, z_tail.data(), z_tail.size());
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            if (fill_ik) {
                auto *p16 = (uint16_t *)z_ik.data();
                uint32_t st = 0x9E3779B9u ^ (uint32_t(c) * 17u) ^ (ch * 2654435761u) ^ ld.sub_idx;
                for (size_t i = 0; i < idx_k_ch_bytes / 2u; ++i) {
                    st = st * 1664525u + 1013904223u;
                    const float v = (float(int32_t(st) >> 16) / 32768.0f) * 0.25f;
                    p16[i] = q38_f32_to_bf16(v);
                }
            }
            rt.session().write_dram(c, ch, ld.idx_k_addr, z_ik.data(), z_ik.size());
        }
    }
}

} // namespace q38dec_wt
