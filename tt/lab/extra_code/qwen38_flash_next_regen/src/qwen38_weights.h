// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Real-weight TTQ + host-RAM PLE loader for unified TP4 Qwen3.8-Flash-Next on QuietBox 2.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "qwen38_fw.h"
#include "qwen38_math.h"
#include "qwen38_ref.h"
#include "qwen38_runtime.h"
#include "requant.h"

namespace q38wt {

// Slice a contiguous range of column-tiles [col_tile0 .. col_tile0 + out_k_tiles) from a 2048-col-chunked BFP4/BFP8
// strip.
inline void slice_strip_cols_contig(const uint8_t *src_strip, uint32_t full_k_tiles, uint32_t wfmt, uint32_t col_tile0,
                                    uint32_t out_k_tiles, uint8_t *dst_strip) {
    const uint32_t data_bytes = (wfmt == TT_Q38_WFMT_BFP4) ? 128u : 256u;
    const uint32_t tile_bytes = 16u + data_bytes;
    for (uint32_t dst_first = 0u; dst_first < out_k_tiles; dst_first += 128u) {
        const uint32_t dst_ct = std::min(128u, out_k_tiles - dst_first);
        uint8_t *dst_chunk = dst_strip + size_t(dst_first) * tile_bytes;
        uint8_t *dst_exp = dst_chunk;
        uint8_t *dst_data = dst_chunk + size_t(dst_ct) * 16u;
        for (uint32_t lt = 0u; lt < dst_ct; ++lt) {
            const uint32_t kt = col_tile0 + dst_first + lt;
            const uint32_t src_first = (kt / 128u) * 128u;
            const uint32_t src_ct = std::min(128u, full_k_tiles - src_first);
            const uint32_t src_lt = kt - src_first;
            const uint8_t *src_chunk = src_strip + size_t(src_first) * tile_bytes;
            std::memcpy(dst_exp + size_t(lt) * 16u, src_chunk + size_t(src_lt) * 16u, 16u);
            std::memcpy(dst_data + size_t(lt) * data_bytes,
                        src_chunk + size_t(src_ct) * 16u + size_t(src_lt) * data_bytes, data_bytes);
        }
    }
}

inline void unpack_bfp8_strip_row(const uint8_t *strip, uint32_t cols, uint32_t row_in_strip, float *out) {
    const uint32_t k_tiles = cols / 16u;
    for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
        const uint32_t ct = std::min(128u, k_tiles - first_t);
        const uint8_t *chunk = strip + size_t(first_t) * 272u;
        const uint8_t *exps = chunk;
        const uint8_t *data = chunk + size_t(ct) * 16u;
        for (uint32_t lt = 0u; lt < ct; ++lt) {
            const uint32_t kt = first_t + lt;
            const uint8_t exp = exps[lt * 16u + row_in_strip];
            if (exp == 0u) {
                std::memset(out + kt * 16u, 0, 16u * sizeof(float));
                continue;
            }
            const float scale = std::ldexp(1.0f, int(exp) - 127 - 6);
            const uint8_t *dp = data + size_t(lt) * 256u + size_t(row_in_strip) * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) {
                const uint8_t b = dp[k];
                const uint32_t mag = b & 0x7Fu;
                out[kt * 16u + k] = mag ? ((b & 0x80u) ? -scale * float(mag) : scale * float(mag)) : 0.0f;
            }
        }
    }
}

// Format-aware readers for 1D/linear TTQ tensors (handles both BF16 and F32 safely).
inline void read_ttq_f32_slice(const TtqFile &ttq, const TtqRecord &rec, size_t elem_off, size_t count, float *out) {
    if (rec.format == ttq_format_f32_linear) {
        if ((elem_off + count) * sizeof(float) > rec.size) {
            throw std::runtime_error(std::string("F32 slice out of bounds: ") + rec.name);
        }
        std::memcpy(out, (const float *)ttq.data(rec) + elem_off, count * sizeof(float));
    } else if (rec.format == ttq_format_bf16_linear) {
        if ((elem_off + count) * sizeof(uint16_t) > rec.size) {
            throw std::runtime_error(std::string("BF16 slice out of bounds: ") + rec.name);
        }
        const auto *src = (const uint16_t *)ttq.data(rec) + elem_off;
        for (size_t i = 0; i < count; ++i) {
            out[i] = q38_bf16_to_f32(src[i]);
        }
    } else {
        throw std::runtime_error(std::string("unexpected TTQ format for F32 read: ") + rec.name);
    }
}

inline void read_ttq_bf16_slice(const TtqFile &ttq, const TtqRecord &rec, size_t elem_off, size_t count,
                                uint16_t *out) {
    if (rec.format == ttq_format_bf16_linear) {
        if ((elem_off + count) * sizeof(uint16_t) > rec.size) {
            throw std::runtime_error(std::string("BF16 slice out of bounds: ") + rec.name);
        }
        std::memcpy(out, (const uint16_t *)ttq.data(rec) + elem_off, count * sizeof(uint16_t));
    } else if (rec.format == ttq_format_f32_linear) {
        if ((elem_off + count) * sizeof(float) > rec.size) {
            throw std::runtime_error(std::string("F32->BF16 slice out of bounds: ") + rec.name);
        }
        const auto *src = (const float *)ttq.data(rec) + elem_off;
        for (size_t i = 0; i < count; ++i) {
            out[i] = q38_f32_to_bf16(src[i]);
        }
    } else {
        throw std::runtime_error(std::string("unexpected TTQ format for BF16 read: ") + rec.name);
    }
}

// Host-RAM memory-mapped 28.80 GB BFP4 PLE n-gram table (90 B per 160-dim head row).
class HostPleTable {
  public:
    HostPleTable() = default;
    ~HostPleTable() {
        close_table();
    }
    HostPleTable(const HostPleTable &) = delete;
    HostPleTable &operator=(const HostPleTable &) = delete;

    void open_table(const std::string &path) {
        spec_ = qwen38::build_ple_hash_spec();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("cannot open PLE table: " + path);
        }
        struct stat st{};
        if (fstat(fd_, &st) != 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("fstat failed on PLE table: " + path);
        }
        size_ = size_t(st.st_size);
        const size_t min_bytes = size_t(spec_.total_rows) * 90u;
        if (size_ < min_bytes) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("PLE table truncated");
        }
        void *p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("mmap failed on PLE table");
        }
        data_ = (const uint8_t *)p;
        madvise(p, size_, MADV_RANDOM);
        reset_history();
    }

    void close_table() {
        if (data_) {
            munmap((void *)data_, size_);
            data_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    void reset_history() {
        prev_[0] = qwen38::kEosTokenId;
        prev_[1] = qwen38::kEosTokenId;
    }

    void save_history(uint64_t out_prev[2]) const {
        out_prev[0] = prev_[0];
        out_prev[1] = prev_[1];
    }

    void restore_history(const uint64_t in_prev[2]) {
        prev_[0] = in_prev[0];
        prev_[1] = in_prev[1];
    }

    // Look up one token's 16 x 160 = 2560 BF16 PLE embedding vector using an explicit per-slot history.
    void lookup_token_with_prev(uint64_t token_id, uint64_t prev[2], uint16_t out_2560[TT_Q38_DIM]) const {
        uint32_t rows[qwen38::kPleHeads];
        qwen38::ple_hash_token(spec_, token_id, prev, rows);
        for (uint32_t h = 0u; h < qwen38::kPleHeads; ++h) {
            unpack_ple_bfp4_row160(data_ + size_t(rows[h]) * 90u, out_2560 + h * 160u);
        }
    }

    // Look up one token's 16 x 160 = 2560 BF16 PLE embedding vector (and advance n-gram history).
    void lookup_token(uint64_t token_id, uint16_t out_2560[TT_Q38_DIM]) {
        lookup_token_with_prev(token_id, prev_, out_2560);
    }

  private:
    int fd_ = -1;
    size_t size_ = 0u;
    const uint8_t *data_ = nullptr;
    qwen38::PleHashSpec spec_{};
    uint64_t prev_[2] = {qwen38::kEosTokenId, qwen38::kEosTokenId};
};

inline uint32_t upload_striped_norm_2560(q38rt::Qwen38Runtime &rt, const std::vector<const uint16_t *> &chip_vecs) {
    const uint32_t nw = rt.num_workers();
    const uint32_t sub_cnt = nw / TT_Q38_DRAM_CHANNELS;
    const uint32_t max_s = (160u + nw - 1u) / nw;
    const uint32_t slot_b = ((max_s * 32u) + 63u) & ~63u;
    const uint32_t base = rt.alloc_dram_all_ch(sub_cnt * slot_b);
    std::vector<uint8_t> ch_buf(sub_cnt * slot_b, 0u);
    for (size_t c = 0; c < rt.num_chips(); ++c) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(ch_buf.begin(), ch_buf.end(), 0u);
            for (uint32_t sub = 0u; sub < sub_cnt; ++sub) {
                const uint32_t w = ch * sub_cnt + sub;
                uint32_t s0 = 0u, s1 = 0u;
                q38_strip_range(160u, w, nw, s0, s1);
                if (s1 > s0) {
                    std::memcpy(ch_buf.data() + sub * slot_b, chip_vecs[c] + s0 * 16u, (s1 - s0) * 32u);
                }
            }
            rt.session().write_dram(c, ch, base, ch_buf.data(), ch_buf.size());
        }
    }
    return base | 1u; // bit 0 = 8-ch striped per worker (safe across full 4 GiB/ch since base is 64B-aligned!)
}

inline Qwen38GrDesc upload_gr(q38rt::Qwen38Runtime &rt, const TtqFile &ttq, const std::string &prefix,
                              bool has_inject) {
    const size_t nc = rt.num_chips();
    Qwen38GrDesc gr{};
    const auto &rn = ttq.require(prefix + "hc_norm.weight");
    const auto *nw = (const uint16_t *)ttq.data(rn);
    // Store pre-added FP32 (1.0f + w) [2560] on ch0 (10 KB) with bit 1 tag for coordinator SFPU RMSNorm!
    const uint32_t hc_dram = rt.alloc_dram_ch0(TT_Q38_DIM * sizeof(float));
    std::vector<float> hc_f32(TT_Q38_DIM);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
            hc_f32[i] = 1.0f + q38_bf16_to_f32(nw[c * TT_Q38_DIM + i]);
        }
        rt.session().write_dram(c, 0u, hc_dram, hc_f32.data(), hc_f32.size() * sizeof(float));
    }
    gr.hc_norm_addr = hc_dram | 2u;

    const auto &rd = ttq.require(prefix + "input_mix_weight_down.weight");
    const auto *dw = (const uint8_t *)ttq.data(rd);
    const uint32_t down_strips = has_inject ? 21u : 20u;
    std::vector<std::vector<uint8_t>> down_c(nc, std::vector<uint8_t>(down_strips * TT_Q38_DIM * 17u));
    std::vector<const uint8_t *> down_p(nc);
    const uint16_t *iw =
        has_inject ? (const uint16_t *)ttq.data(ttq.require(prefix + "block_inject_weight.weight")) : nullptr;
    std::vector<float> inj_f32(16u * TT_Q38_DIM, 0.0f);
    std::vector<uint8_t> tmp_strip(TT_Q38_DIM * 17u);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t s = 0u; s < 20u; ++s) {
            uint8_t *dst = down_c[c].data() + size_t(s) * TT_Q38_DIM * 17u;
            for (uint32_t q = 0u; q < 4u; ++q) {
                slice_strip_cols_contig(dw + size_t(s) * 10240u * 17u, 640u, TT_Q38_WFMT_BFP8,
                                        uint32_t(c) * 160u + q * 40u, 40u, dst + size_t(q) * 40u * 272u);
            }
        }
        if (has_inject) {
            // Fuse block_inject_weight [4, 2560] as strip 20 of down_proj, quarter-packed (4 x 40 k-tiles)!
            std::fill(inj_f32.begin(), inj_f32.end(), 0.0f);
            for (uint32_t k = 0u; k < 4u; ++k) {
                for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                    inj_f32[k * TT_Q38_DIM + i] = q38_bf16_to_f32(iw[k * 10240u + c * TT_Q38_DIM + i]);
                }
            }
            pack_bfp8_qstrip(inj_f32.data(), TT_Q38_DIM, tmp_strip.data());
            uint8_t *dst = down_c[c].data() + 20u * TT_Q38_DIM * 17u;
            for (uint32_t q = 0u; q < 4u; ++q) {
                slice_strip_cols_contig(tmp_strip.data(), 160u, TT_Q38_WFMT_BFP8, q * 40u, 40u,
                                        dst + size_t(q) * 40u * 272u);
            }
        }
        down_p[c] = down_c[c].data();
    }
    gr.inject_w_addr = 0u;
    gr.down_proj = rt.upload_mat_strips(TT_Q38_DIM, down_strips, TT_Q38_WFMT_BFP8, down_p);
    gr.down_proj.dram_addr |= 1u; // bit 0 = 4x40-tile quarter-packed for K-split4!

    const auto &ru = ttq.require(prefix + "input_mix_weight_up.weight");
    const auto *uw = (const uint8_t *)ttq.data(ru);
    std::vector<const uint8_t *> up_p(nc);
    for (size_t c = 0; c < nc; ++c) {
        up_p[c] = uw + size_t(c) * 160u * TT_Q38_GR_RANK * 17u;
    }
    gr.up_proj = rt.upload_mat_strips(TT_Q38_GR_RANK, 160u, TT_Q38_WFMT_BFP8, up_p);
    return gr;
}

inline void upload_moe_weights(q38rt::Qwen38Runtime &rt, const TtqFile &ttq, const std::string &prefix,
                               Qwen38LayerDesc &ld) {
    const size_t nc = rt.num_chips();
    // 1. BF16 Router [512, 2560] -> 32 Tensix BF16 strips replicated on all chips (exact BF16 routing!).
    const auto &rg = ttq.require(prefix + "mlp.gate.weight");
    const auto *gw = (const uint16_t *)ttq.data(rg);
    std::vector<uint8_t> r_strips(32u * TT_Q38_DIM * 32u);
    for (uint32_t s = 0u; s < 32u; ++s) {
        pack_bf16_tensix_rows(gw + size_t(s) * 16u * TT_Q38_DIM, TT_Q38_DIM,
                              r_strips.data() + size_t(s) * TT_Q38_DIM * 32u);
    }
    std::vector<const uint8_t *> rp(nc, r_strips.data());
    ld.router_mat = rt.upload_mat_strips(TT_Q38_DIM, 32u, TT_Q38_WFMT_BF16, rp);

    // 2. Shared expert gate (8-ch striped per worker -> 0 ch0 read/mcast!) + gate_up + down.
    const auto &rsg = ttq.require(prefix + "mlp.shared_expert_gate.weight");
    std::vector<const uint16_t *> sg_p(nc, (const uint16_t *)ttq.data(rsg));
    ld.shared_gate_w_addr = upload_striped_norm_2560(rt, sg_p);
    const auto &rs_g = ttq.require(prefix + "mlp.shared_expert.gate_proj.weight");
    const auto &rs_u = ttq.require(prefix + "mlp.shared_expert.up_proj.weight");
    const auto &rs_d = ttq.require(prefix + "mlp.shared_expert.down_proj.weight");
    const uint32_t sb_2560 = TT_Q38_DIM * 17u;
    std::vector<std::vector<uint8_t>> sgu_c(nc, std::vector<uint8_t>(20u * sb_2560));
    std::vector<std::vector<uint8_t>> sdn_c(nc, std::vector<uint8_t>(160u * TT_Q38_MOE_INTER_CHIP * 17u));
    std::vector<const uint8_t *> sgu_p(nc), sdn_p(nc);
    for (size_t c = 0; c < nc; ++c) {
        std::memcpy(sgu_c[c].data(), (const uint8_t *)ttq.data(rs_g) + c * 10u * sb_2560, 10u * sb_2560);
        std::memcpy(sgu_c[c].data() + 10u * sb_2560, (const uint8_t *)ttq.data(rs_u) + c * 10u * sb_2560,
                    10u * sb_2560);
        for (uint32_t s = 0u; s < 160u; ++s) {
            slice_strip_cols_contig((const uint8_t *)ttq.data(rs_d) + size_t(s) * 640u * 17u, 40u, TT_Q38_WFMT_BFP8,
                                    uint32_t(c) * 10u, 10u, sdn_c[c].data() + size_t(s) * TT_Q38_MOE_INTER_CHIP * 17u);
        }
        sgu_p[c] = sgu_c[c].data();
        sdn_p[c] = sdn_c[c].data();
    }
    ld.sh_gate_up = rt.upload_mat_strips(TT_Q38_DIM, 20u, TT_Q38_WFMT_BFP8, sgu_p);
    // Store sh_down in exact channel-interleaved (ch + q*8) order as moe_down & tag bit 0 for zero-mcast fusion!
    constexpr uint32_t kShDnRaw = TT_Q38_MOE_INTER_CHIP * 17u;
    constexpr uint32_t kShDnSb = (kShDnRaw + 63u) & ~63u; // 2752 B
    const uint32_t sh_dn_dram = rt.alloc_dram_all_ch(20u * kShDnSb);
    std::vector<uint8_t> sh_dn_ch(20u * kShDnSb, 0u);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(sh_dn_ch.begin(), sh_dn_ch.end(), 0u);
            for (uint32_t q = 0u; q < 20u; ++q) {
                const uint32_t s = q * 8u + ch;
                std::memcpy(sh_dn_ch.data() + q * kShDnSb, sdn_c[c].data() + size_t(s) * kShDnRaw, kShDnRaw);
            }
            rt.session().write_dram(c, ch, sh_dn_dram, sh_dn_ch.data(), sh_dn_ch.size());
        }
    }
    ld.sh_down.dram_addr = sh_dn_dram | 1u;
    ld.sh_down.cols = TT_Q38_MOE_INTER_CHIP;
    ld.sh_down.total_strips = 160u;
    ld.sh_down.wfmt = TT_Q38_WFMT_BFP8;
    ld.sh_down.strip_bytes = kShDnSb;
    ld.sh_down.max_strips_per_w = (20u + (rt.num_workers() / 8u) - 1u) / (rt.num_workers() / 8u);

    // 3. 512 Routed BFP4 experts: zero-pad pair-striped gate_up (29.49 MB/ch) & 64B-aligned down (15.07 MB/ch)!
    const auto &regu = ttq.require(prefix + "mlp.experts.gate_up_proj");
    const auto &redn = ttq.require(prefix + "mlp.experts.down_proj");
    const auto *egu_base = (const uint8_t *)ttq.data(regu);
    const auto *edn_base = (const uint8_t *)ttq.data(redn);
    constexpr uint32_t kGuSb = TT_Q38_DIM * 9u;
    constexpr uint32_t kDnRaw = TT_Q38_MOE_INTER_CHIP * 9u;
    constexpr uint32_t kDnSb = (kDnRaw + 63u) & ~63u;
    ld.moe_gu_dram_addr = rt.alloc_dram_all_ch(256u * 5u * kGuSb);
    ld.moe_down_dram_addr = rt.alloc_dram_all_ch(512u * 20u * kDnSb);

    std::vector<uint8_t> gu_ch(256u * 5u * kGuSb);
    std::vector<uint8_t> dn_ch(512u * 20u * kDnSb, 0u);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            for (uint32_t pair = 0u; pair < 256u; ++pair) {
                for (uint32_t k = 0u; k < 5u; ++k) {
                    const uint32_t gs = k * 8u + ch;
                    const uint32_t e = pair * 2u + (gs >= 20u ? 1u : 0u);
                    const uint32_t s = (gs >= 20u) ? (gs - 20u) : gs;
                    const uint32_t src_s = (s < 10u) ? (uint32_t(c) * 10u + s) : (40u + uint32_t(c) * 10u + (s - 10u));
                    std::memcpy(gu_ch.data() + (pair * 5u + k) * kGuSb, egu_base + (size_t(e) * 80u + src_s) * kGuSb,
                                kGuSb);
                }
            }
            rt.session().write_dram(c, ch, ld.moe_gu_dram_addr, gu_ch.data(), gu_ch.size());

            std::fill(dn_ch.begin(), dn_ch.end(), 0u);
            for (uint32_t e = 0u; e < 512u; ++e) {
                for (uint32_t q = 0u; q < 20u; ++q) {
                    const uint32_t s = q * 8u + ch;
                    slice_strip_cols_contig(edn_base + (size_t(e) * 160u + s) * 640u * 9u, 40u, TT_Q38_WFMT_BFP4,
                                            uint32_t(c) * 10u, 10u, dn_ch.data() + (e * 20u + q) * kDnSb);
                }
            }
            rt.session().write_dram(c, ch, ld.moe_down_dram_addr, dn_ch.data(), dn_ch.size());
        }
    }
}

} // namespace q38wt
