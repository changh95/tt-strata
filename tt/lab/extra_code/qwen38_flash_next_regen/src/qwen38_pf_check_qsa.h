// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Step 2 QSA Flash + Sparse Indexer Verification Gate (`pf-qsa`):
// - Verifies dense causal Flash SDPA (`pos0 = 0`, non-4-multiple `valid_len` testing `QsaTail` + BFP8 KV + `idx_k`)
// - EXPLICITLY verifies sparse indexer + `B_q = 16` union Flash SDPA past `pos = 4096+` (`pos = 4096..4159` on sim,
//   `pos = 4096..6144` on 480c silicon!) against exact `qwen38::qsa_indexer_select_blocks` + `qwen38::qsa_head_attention`!
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "qwen38_math.h"
#include "qwen38_pf_rt.h"
#include "qwen38_ref.h"
#include "requant.h"

namespace q38pf_chk {

inline void pack_kv4_bfp8_host(const float *tok4_x_256, uint8_t *out_1088) {
    uint8_t *exps = out_1088;
    uint8_t *dat = out_1088 + 64u;
    for (uint32_t row = 0u; row < 64u; ++row) {
        pack_bfp8_section(tok4_x_256 + row * 16u, exps + row, dat + row * 16u);
    }
}

inline void unpack_kv4_bfp8_host(const uint8_t *in_1088, float *tok4_x_256) {
    const uint8_t *exps = in_1088;
    const uint8_t *dat = in_1088 + 64u;
    for (uint32_t row = 0u; row < 64u; ++row) {
        const uint8_t e = exps[row];
        for (uint32_t l = 0u; l < 16u; ++l) {
            const uint8_t b = dat[row * 16u + l];
            if (e == 0u || (b & 0x7Fu) == 0u) {
                tok4_x_256[row * 16u + l] = 0.0f;
            } else {
                const float v = std::ldexp(float(b & 0x7Fu), int(e) - 127 - 6);
                tok4_x_256[row * 16u + l] = (b & 0x80u) ? -v : v;
            }
        }
    }
}

template <typename Rng, typename PackA, typename PackW>
bool check_qsa_gate(q38pf_rt::Qwen38PfRuntime &rt, PackA pack_a, PackW pack_w) {
    const bool sil = rt.is_silicon();
    const size_t nc = rt.num_chips();
    const uint32_t T = sil ? 2048u : (nc == 4u ? 256u : 64u);
    const uint32_t max_seq = 6144u + 64u;
    const uint32_t m_blocks = T >> 6;
    const uint32_t sm = m_blocks / uint32_t(nc);
    const uint32_t ch_slots = (sm + 7u) >> 3;
    const uint32_t max_blks = (max_seq + 3u) / 4u;
    const uint32_t blks_per_ch = (((max_blks + 7u) / 8u) + 15u) & ~15u;

    std::vector<PfLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(PfLayerDesc));
    PfGlobalDesc gd{};
    PfPleDesc ple{};
    PfScratchDesc sc{};
    gd.max_seq_len = max_seq;
    gd.rope_addr = rt.alloc_dram_ch0(max_seq * 256u);

    sc.x_act_addr = rt.alloc_dram_all_ch(4u * 1024u * 1024u);
    sc.proj_out_addr = rt.alloc_dram_all_ch(((m_blocks + 7u) >> 3) * 66u * 8192u);
    sc.sub_in_addr = rt.alloc_dram_all_ch(((m_blocks + 7u) >> 3) * 24u * 8192u);
    sc.rs_src_addr = rt.alloc_dram_all_ch(uint32_t(nc) * ch_slots * 40u * 8192u);
    sc.rs_dst_addr = rt.alloc_dram_all_ch(uint32_t(nc) * ch_slots * 40u * 8192u);
    sc.aux_work_addr = rt.alloc_dram_all_ch(8u * 1024u * 1024u);
    sc.aux_work_bytes = 8u * 1024u * 1024u;

    PfLayerDesc &ld = layers[0];
    ld.is_qsa = 1u;
    ld.proj_n_blocks = 66u;
    ld.proj_mm_addr = rt.alloc_dram_all_ch(66u * 160u * 1088u);
    ld.out_mm_addr = rt.alloc_dram_all_ch(40u * 96u * 1088u);
    ld.param0_addr = rt.alloc_dram_ch0(1536u);
    ld.aux_state_addr = rt.alloc_dram_ch0(10240u);
    ld.state_addr = rt.alloc_dram_all_ch(blks_per_ch * TT_Q38_KV_BFP8_BLK_BYTES);
    ld.idx_k_addr = rt.alloc_dram_all_ch(blks_per_ch * 256u);

    // Precompute exact RoPE table `[max_seq][64 F32]`.
    std::vector<float> rope(size_t(max_seq) * 64u);
    for (uint32_t p = 0u; p < max_seq; ++p) {
        for (uint32_t i = 0u; i < 32u; ++i) {
            const double inv_f = 1.0 / std::pow(qwen38::kRopeTheta, double(2u * i) / 64.0);
            const double ang = double(p) * inv_f;
            rope[size_t(p) * 64u + i] = float(std::cos(ang));
            rope[size_t(p) * 64u + 32u + i] = float(std::sin(ang));
        }
    }
    Rng rng;
    std::vector<float> af(size_t(T) * TT_Q38_DIM), pf(4224u * TT_Q38_DIM, 0.0f), of(2560u * 1536u, 0.0f), aq, pq, oq;
    for (float &v : af)
        v = rng.next_f32() * 0.4f;
    for (float &v : pf)
        v = rng.next_f32() * 0.08f;
    for (float &v : of)
        v = rng.next_f32() * 0.08f;
    pack_a(rt, sc.x_act_addr, af, T, TT_Q38_DIM, 16u, false, aq);
    if (nc == 4u && (sm & 7u) != 0u) {
        std::vector<uint8_t> blk(40u * 8192u);
        for (uint32_t gm = 0u; gm < m_blocks; ++gm) {
            rt.session().read_dram(0u, gm & 7u, sc.x_act_addr + (gm >> 3) * 40u * 8192u, blk.data(), blk.size());
            const uint32_t s = gm / sm, lgm = gm - s * sm;
            for (size_t c = 0; c < nc; ++c)
                rt.session().write_dram(c, lgm & 7u, sc.x_act_addr + (s * ch_slots + (lgm >> 3)) * 40u * 8192u,
                                        blk.data(), blk.size());
        }
    }
    pack_w(rt, ld.proj_mm_addr, pf, 4224u, TT_Q38_DIM, 16u, TT_MM_FMT_BFP8, pq);
    pack_w(rt, ld.out_mm_addr, of, 2560u, 1536u, 16u, TT_MM_FMT_BFP8, oq);

    uint16_t p0_w[768];
    for (auto &v : p0_w)
        v = q38_f32_to_bf16(rng.next_f32() * 0.25f);
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple, sc);
        rt.session().write_dram(c, 0u, gd.rope_addr, rope.data(), rope.size() * 4u);
        rt.session().write_dram(c, 0u, ld.param0_addr, p0_w, 1536u);
    }

    auto run_qsa_case = [&](const char *tag, uint32_t pos0, uint32_t valid_len,
                            const std::vector<float> &pre_k_q, const std::vector<float> &pre_v_q,
                            const std::vector<float> &pre_ik) -> bool {
        PfCmd cmd{};
        cmd.op = TT_PF_OP_QSA_TEST;
        cmd.pos0 = pos0;
        cmd.seq_len = T;
        cmd.valid_len = valid_len;
        cmd.layer_start = 0u;
        cmd.flags = (pos0 == 0u) ? (TT_PF_FLAG_RELOAD_DESC | TT_PF_FLAG_RESET_STATE) : 0u;
        std::vector<PfStatus> sts;
        rt.run_cmd(cmd, sts, 120.0);
        if (sil && pos0 == 0u) {
            cmd.flags = TT_PF_FLAG_RESET_STATE;
            rt.run_cmd(cmd, sts, 120.0);
        }
        uint32_t mc = 0u;
        for (const auto &s : sts)
            mc = std::max(mc, s.total_cycles);
        const double ms = double(mc) / 1350000.0;

        // Read chip 0's `proj_out` for exact CPU reference verification (last valid token + middle token!).
        std::vector<uint16_t> proj_tok(size_t(valid_len) * 4224u);
        for (uint32_t gm = 0u; gm < m_blocks; ++gm) {
            const uint32_t t0 = gm << 6;
            if (t0 >= valid_len)
                break;
            const uint32_t nr = std::min(64u, valid_len - t0);
            std::vector<uint16_t> mbuf(66u * 4096u);
            rt.session().read_dram(0u, gm & 7u, sc.proj_out_addr + (gm >> 3) * 66u * 8192u, mbuf.data(),
                                   mbuf.size() * 2u);
            for (uint32_t r = 0u; r < nr; ++r) {
                for (uint32_t s = 0u; s < 264u; ++s) {
                    const uint16_t *sp = mbuf.data() + (s >> 2) * 4096u + ((s & 3u) * 64u + r) * 16u;
                    std::memcpy(proj_tok.data() + size_t(t0 + r) * 4224u + s * 16u, sp, 32u);
                }
            }
        }
        // Build complete K/V/idx_k arrays `[0 .. pos0 + valid_len - 1]` using exact BFP8 quantized cache!
        const uint32_t end_pos = pos0 + valid_len;
        const uint32_t end_blk = end_pos >> 2;
        std::vector<float> all_k(size_t(end_pos) * 256u, 0.0f), all_v(size_t(end_pos) * 256u, 0.0f);
        std::vector<float> all_ik(size_t(end_blk) * 128u, 0.0f);
        if (pos0 > 0u) {
            std::memcpy(all_k.data(), pre_k_q.data(), size_t(pos0) * 256u * 4u);
            std::memcpy(all_v.data(), pre_v_q.data(), size_t(pos0) * 256u * 4u);
            std::memcpy(all_ik.data(), pre_ik.data(), size_t(pos0 >> 2) * 128u * 4u);
        }
        auto norm_rope_h = [&](float *v, const uint16_t *w, uint32_t dim, uint32_t pos) {
            float sq = 0.0f;
            for (uint32_t d = 0u; d < dim; ++d)
                sq += v[d] * v[d];
            const float ir = q38_rsqrtf(sq / float(dim) + 1e-6f);
            for (uint32_t d = 0u; d < dim; ++d)
                v[d] = q38_bf16_to_f32(q38_f32_to_bf16(v[d] * ir * (1.0f + q38_bf16_to_f32(w[d]))));
            for (uint32_t i = 0u; i < 32u; ++i) {
                const float c = rope[size_t(pos) * 64u + i], s = rope[size_t(pos) * 64u + 32u + i];
                const float x0 = v[i], x1 = v[i + 32u];
                v[i] = x0 * c - x1 * s;
                v[i + 32u] = x1 * c + x0 * s;
            }
        };
        std::vector<float> raw_ik(size_t(valid_len) * 128u);
        for (uint32_t t = 0u; t < valid_len; ++t) {
            const uint16_t *pt = proj_tok.data() + size_t(t) * 4224u;
            float *kd = all_k.data() + size_t(pos0 + t) * 256u;
            float *vd = all_v.data() + size_t(pos0 + t) * 256u;
            for (uint32_t d = 0u; d < 256u; ++d) {
                kd[d] = q38_bf16_to_f32(pt[3072u + d]);
                vd[d] = q38_bf16_to_f32(pt[3328u + d]);
            }
            norm_rope_h(kd, p0_w + 256u, 256u, pos0 + t);
            for (uint32_t d = 0u; d < 128u; ++d)
                raw_ik[size_t(t) * 128u + d] = q38_bf16_to_f32(pt[4096u + d]);
        }
        // Quantize completed blocks `[pos0>>2 .. end_blk)` in BFP8 matching hardware `ld.state_addr` + compute `idx_k`!
        for (uint32_t b = pos0 >> 2; b < end_blk; ++b) {
            uint8_t kb[1088], vb[1088];
            pack_kv4_bfp8_host(all_k.data() + size_t(b * 4u) * 256u, kb);
            pack_kv4_bfp8_host(all_v.data() + size_t(b * 4u) * 256u, vb);
            unpack_kv4_bfp8_host(kb, all_k.data() + size_t(b * 4u) * 256u);
            unpack_kv4_bfp8_host(vb, all_v.data() + size_t(b * 4u) * 256u);
            float *ikd = all_ik.data() + size_t(b) * 128u;
            for (uint32_t d = 0u; d < 128u; ++d) {
                const uint32_t t0 = b * 4u - pos0;
                ikd[d] = 0.25f * (raw_ik[size_t(t0) * 128u + d] + raw_ik[size_t(t0 + 1u) * 128u + d] +
                                  raw_ik[size_t(t0 + 2u) * 128u + d] + raw_ik[size_t(t0 + 3u) * 128u + d]);
            }
            norm_rope_h(ikd, p0_w + 640u, 128u, b * 4u);
            for (uint32_t d = 0u; d < 128u; ++d)
                ikd[d] = q38_bf16_to_f32(q38_f32_to_bf16(ikd[d]));
        }

        // Verify 2 sampled tokens (`t = 0` and `t = valid_len - 1`):
        // - For `sparse4K+`: verify BOTH `top512_overlap >= 508/512` vs FP32 host indexer AND exact Flash SDPA
        //   (`rel_rms < 0.015`) over the device's selected blocks!
        const uint32_t chk_ts[2] = {0u, valid_len - 1u};
        double sq_err = 0.0, sq_ref = 0.0;
        uint32_t min_ovl = 512u;
        for (uint32_t t : chk_ts) {
            const uint32_t p = pos0 + t, n_cb = p >> 2;
            const uint16_t *pt = proj_tok.data() + size_t(t) * 4224u;
            std::vector<uint32_t> sel_b;
            if (n_cb <= qwen38::kIdxTopBlocks) {
                sel_b.resize(n_cb);
                for (uint32_t b = 0u; b < n_cb; ++b)
                    sel_b[b] = b;
            } else {
                float q_idx[4 * 128];
                for (uint32_t ih = 0u; ih < 4u; ++ih) {
                    for (uint32_t d = 0u; d < 128u; ++d)
                        q_idx[ih * 128u + d] = q38_bf16_to_f32(pt[3584u + ih * 128u + d]);
                    norm_rope_h(q_idx + ih * 128u, p0_w + 512u, 128u, p);
                    for (uint32_t d = 0u; d < 128u; ++d)
                        q_idx[ih * 128u + d] = q38_bf16_to_f32(q38_f32_to_bf16(q_idx[ih * 128u + d]));
                }
                std::vector<uint32_t> ref_sel(qwen38::kIdxTopBlocks);
                const uint32_t keep = qwen38::qsa_indexer_select_blocks(q_idx, all_ik.data(), n_cb, ref_sel.data());
                ref_sel.resize(keep);
                uint16_t dev_sel[512];
                const uint32_t sel_addr =
                    (nc == 4u && (T & 255u) == 0u)
                        ? (sc.aux_work_addr + 0x3A0000u + ((t >> 6) & 3u) * (((T >> 2) >> 3) * 1024u) +
                           ((((t >> 8) << 6) | (t & 63u)) >> 3) * 1024u)
                        : (sc.aux_work_addr + 0x3A0000u + (t >> 3) * 1024u);
                rt.session().read_dram(0u, t & 7u, sel_addr, dev_sel, 1024u);
                std::vector<uint8_t> mark(n_cb, 0u);
                for (uint32_t b : ref_sel)
                    mark[b] = 1u;
                uint32_t ovl = 0u;
                sel_b.resize(512u);
                for (uint32_t i = 0u; i < 512u; ++i) {
                    sel_b[i] = dev_sel[i];
                    if (dev_sel[i] < n_cb && mark[dev_sel[i]])
                        ++ovl;
                }
                min_ovl = std::min(min_ovl, ovl);
            }
            const uint32_t tail_t0 = p & ~3u, n_tail = p - tail_t0 + 1u;
            const uint32_t n_sel = uint32_t(sel_b.size()) * 4u + n_tail;
            std::vector<float> ks(size_t(n_sel) * 256u), vs(size_t(n_sel) * 256u);
            for (size_t i = 0; i < sel_b.size(); ++i) {
                std::memcpy(ks.data() + i * 1024u, all_k.data() + size_t(sel_b[i] * 4u) * 256u, 4096u);
                std::memcpy(vs.data() + i * 1024u, all_v.data() + size_t(sel_b[i] * 4u) * 256u, 4096u);
            }
            for (uint32_t s = 0u; s < n_tail; ++s) {
                std::memcpy(ks.data() + (sel_b.size() * 4u + s) * 256u, all_k.data() + size_t(tail_t0 + s) * 256u, 1024u);
                std::memcpy(vs.data() + (sel_b.size() * 4u + s) * 256u, all_v.data() + size_t(tail_t0 + s) * 256u, 1024u);
            }
            const uint32_t gm = t >> 6, lr = t & 63u;
            std::vector<uint16_t> sb_got(24u * 4096u);
            rt.session().read_dram(0u, gm & 7u, sc.sub_in_addr + (gm >> 3) * 24u * 8192u, sb_got.data(),
                                   sb_got.size() * 2u);
            for (uint32_t qh = 0u; qh < 6u; ++qh) {
                float qv[256], gv[256], ov[256];
                for (uint32_t d = 0u; d < 256u; ++d) {
                    qv[d] = q38_bf16_to_f32(pt[qh * 256u + d]);
                    gv[d] = q38_bf16_to_f32(pt[1536u + qh * 256u + d]);
                }
                norm_rope_h(qv, p0_w, 256u, p);
                qwen38::qsa_head_attention(qv, ks.data(), vs.data(), n_sel, gv, ov);
                for (uint32_t f = 0u; f < 16u; ++f) {
                    const uint32_t st = qh * 16u + f;
                    const uint16_t *sp = sb_got.data() + (st >> 2) * 4096u + ((st & 3u) * 64u + lr) * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        const double d = double(q38_bf16_to_f32(sp[l])) - double(ov[f * 16u + l]);
                        sq_err += d * d;
                        sq_ref += double(ov[f * 16u + l]) * double(ov[f * 16u + l]);
                    }
                }
            }
        }
        const double rel = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
        const bool pass = (rel < 0.015) && (min_ovl >= 508u);
        std::printf("  [%s] pf-qsa %-10s pos=%u..%u rel_rms=%.3e idx_ovl=%u/512 | total=%.3f ms "
                    "(proj=%.3f prep=%.3f idx=%.3f flash=%.3f [kvW=%.3f unp=%.3f tr=%.3f qk=%.3f sm=%.3f pv=%.3f acc=%.3f] out+rs=%.3f) | proj12L=%.1f ms\n",
                    pass ? "PASS" : "FAIL", tag, pos0, pos0 + valid_len, rel, min_ovl, ms,
                    double(sts[0].stage_cycles[0]) / 1350000.0, double(sts[0].stage_cycles[1]) / 1350000.0,
                    double(sts[0].stage_cycles[2]) / 1350000.0, double(sts[0].stage_cycles[3]) / 1350000.0,
                    double(sts[0].stage_cycles[5]) / 1350000.0, double(sts[0].stage_cycles[6]) / 1350000.0,
                    double(sts[0].stage_cycles[7]) / 1350000.0, double(sts[0].stage_cycles[8]) / 1350000.0,
                    double(sts[0].stage_cycles[9]) / 1350000.0, double(sts[0].stage_cycles[10]) / 1350000.0,
                    double(sts[0].stage_cycles[11]) / 1350000.0,
                    double(sts[0].stage_cycles[4]) / 1350000.0, ms * 12.0);
        std::fflush(stdout);
        return pass;
    };

    // Case 1: Dense causal `pos = 0 .. T-5` (tests non-4-multiple QsaTail + BFP8 KV + idx_k + padding!)
    std::vector<float> empty_f;
    bool ok = run_qsa_case("dense", 0u, T - 5u, empty_f, empty_f, empty_f);

    // Case 2: Sparse `pos = 4096 .. 4096 + T - 3` (pre-populate 1024 blocks in `ld.state_addr` & `ld.idx_k_addr`!)
    const uint32_t pre_pos = 4096u, pre_blks = pre_pos >> 2;
    std::vector<float> pre_k(size_t(pre_pos) * 256u), pre_v(size_t(pre_pos) * 256u), pre_ik(size_t(pre_blks) * 128u);
    for (float &v : pre_k)
        v = rng.next_f32() * 0.5f;
    for (float &v : pre_v)
        v = rng.next_f32() * 0.5f;
    for (float &v : pre_ik)
        v = q38_bf16_to_f32(q38_f32_to_bf16(rng.next_f32() * 0.5f));
    const uint32_t pre_bpc = pre_blks >> 3; // 128 blocks/ch
    const uint32_t pre_gpc = pre_bpc >> 4;  // 8 16-blk strips/ch
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        std::vector<uint8_t> kv_ch(size_t(pre_bpc) * TT_Q38_KV_BFP8_BLK_BYTES, 0u);
        std::vector<uint16_t> ik_ch(size_t(pre_gpc) * 2048u, 0u);
        for (uint32_t lb = 0u; lb < pre_bpc; ++lb) {
            const uint32_t b = lb * 8u + ch;
            uint8_t *dst = kv_ch.data() + size_t(lb) * TT_Q38_KV_BFP8_BLK_BYTES;
            pack_kv4_bfp8_host(pre_k.data() + size_t(b * 4u) * 256u, dst);
            pack_kv4_bfp8_host(pre_v.data() + size_t(b * 4u) * 256u, dst + TT_Q38_KV_BFP8_HALF_BYTES);
            unpack_kv4_bfp8_host(dst, pre_k.data() + size_t(b * 4u) * 256u);
            unpack_kv4_bfp8_host(dst + TT_Q38_KV_BFP8_HALF_BYTES, pre_v.data() + size_t(b * 4u) * 256u);
            const uint32_t g = lb >> 4, row = lb & 15u;
            for (uint32_t kt = 0u; kt < 8u; ++kt)
                for (uint32_t i = 0u; i < 16u; ++i)
                    ik_ch[size_t(g) * 2048u + kt * 256u + i * 16u + row] =
                        q38_f32_to_bf16(pre_ik[size_t(b) * 128u + kt * 16u + i]);
        }
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_dram(c, ch, ld.state_addr, kv_ch.data(), kv_ch.size());
            rt.session().write_dram(c, ch, ld.idx_k_addr, ik_ch.data(), ik_ch.size() * 2u);
        }
    }
    ok = run_qsa_case("sparse4K+", pre_pos, T - 3u, pre_k, pre_v, pre_ik) && ok;
    return ok;
}

} // namespace q38pf_chk
