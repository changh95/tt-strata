// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// QSA, MoE (bfp8/bfp4 default), PLE, Global & Layer-48 MTP weight uploaders for Track 2 `brisc_qwen38_batch_mtp`.
#pragma once

#include "qwen38_bm_weights.h"
#include "qwen38_dec_weights.h"

namespace q38bm_wt {

inline void upload_bm_qsa_raw(q38bm_rt::Qwen38BmRuntime &rt, const std::vector<const uint8_t *> &proj_c,
                              const uint8_t *out_full_bfp8, const uint8_t *param0_1536, uint32_t max_seq_len,
                              uint32_t max_batch, bool kv_bfp4, bool alloc_ckpt, BmLayerDesc &ld) {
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
    ld.out_dram_addr = upload_bm_out_proj(rt, out_full_bfp8, uint32_t(nc) * TT_Q38_QSA_Q_DIM);

    ld.param0_addr = rt.alloc_dram_ch0(1536u);
    const uint32_t tail_per_ch = (max_batch + 7u) / 8u;
    ld.aux_state_addr = rt.alloc_dram_all_ch(tail_per_ch * 10240u);
    if (alloc_ckpt) {
        ld.aux_ckpt_addr = rt.alloc_dram_all_ch(tail_per_ch * 4u * 10240u);
    }
    const uint32_t max_blocks = (max_seq_len + 3u) / 4u;
    const uint32_t blks_per_ch = (((max_blocks + 7u) / 8u) + 15u) & ~15u;
    const uint32_t blk_bytes = kv_bfp4 ? TT_Q38_KV_BFP4_BLK_BYTES : TT_Q38_KV_BFP8_BLK_BYTES;
    ld.state_slot_stride = q38bm_rt::align64(blks_per_ch * blk_bytes);
    ld.aux_slot_stride = q38bm_rt::align64(blks_per_ch * 256u);
    ld.state_addr = rt.alloc_dram_all_ch(max_batch * ld.state_slot_stride);
    ld.idx_k_addr = rt.alloc_dram_all_ch(max_batch * ld.aux_slot_stride);

    std::vector<uint8_t> z_tail(tail_per_ch * 10240u, 0u);
    std::vector<uint8_t> z_kv(ld.state_slot_stride, 0u);
    std::vector<uint8_t> z_ik_slot(ld.aux_slot_stride, 0u);
    std::vector<uint8_t> z_ik(max_batch * ld.aux_slot_stride, 0u);
    const bool fill_ik = (std::getenv("TT_LAB_FILL_IDX_K") && std::getenv("TT_LAB_FILL_IDX_K")[0] == '1');
    for (size_t c = 0; c < nc; ++c) {
        rt.session().write_dram(c, 0u, ld.param0_addr, param0_1536, 1536u);
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            rt.session().write_dram(c, ch, ld.aux_state_addr, z_tail.data(), z_tail.size());
            // Zero-init QSA KV state across all slots so TT_LAB_START_POS>0 never reads stale DRAM exponents!
            for (uint32_t u = 0u; u < max_batch; ++u) {
                rt.session().write_dram(c, ch, ld.state_addr + u * ld.state_slot_stride, z_kv.data(), z_kv.size());
            }
            if (fill_ik) {
                // Replicated identically across all chips & all batch slots (preserves TP4 & B=1..8 parity)!
                auto *p16 = (uint16_t *)z_ik_slot.data();
                uint32_t st = 0x9E3779B9u ^ (ch * 2654435761u) ^ ld.sub_idx;
                for (size_t i = 0; i < z_ik_slot.size() / 2u; ++i) {
                    st = st * 1664525u + 1013904223u;
                    p16[i] = q38_f32_to_bf16((float(int32_t(st) >> 16) / 32768.0f) * 0.25f);
                }
                for (uint32_t u = 0u; u < max_batch; ++u) {
                    std::memcpy(z_ik.data() + size_t(u) * ld.aux_slot_stride, z_ik_slot.data(), ld.aux_slot_stride);
                }
            }
            rt.session().write_dram(c, ch, ld.idx_k_addr, z_ik.data(), z_ik.size());
        }
    }
}

inline void upload_bm_moe_raw(q38bm_rt::Qwen38BmRuntime &rt, const uint16_t *router_bf16, const uint16_t *sh_gate_bf16,
                              const uint8_t *sh_gate_bfp8, const uint8_t *sh_up_bfp8, const uint8_t *sh_dn_bfp8,
                              const uint8_t *egu_bfp4, const uint8_t *edn_bfp4, uint32_t router_wfmt, uint32_t sh_wfmt,
                              BmLayerDesc &ld, uint32_t num_experts = 512u, uint32_t n_exp = 512u,
                              uint32_t top_k = 10u) {
    // num_experts: how many experts' WEIGHT blocks are uploaded (the check tools upload a subset, <= n_exp).
    // n_exp = E (router rows; rtr_s = E/16 + 1 strips, the shared-gate row at index E) and top_k = K: ld.moe_ek = E | K << 16.
    const size_t nc = rt.num_chips();
    if (!q38_moe_ek_valid(n_exp, top_k) || num_experts > n_exp) {
        throw std::runtime_error("upload_bm_moe_raw: bad expert count / top-k");
    }
    ld.moe_ek = q38_pack_moe_ek(n_exp, top_k);
    const uint32_t rtr_s = (n_exp >> 4) + 1u;
    std::vector<uint16_t> r33(size_t(rtr_s) * 16u * TT_Q38_DIM, 0u);
    std::memcpy(r33.data(), router_bf16, size_t(n_exp) * TT_Q38_DIM * sizeof(uint16_t));
    std::memcpy(r33.data() + size_t(n_exp) * TT_Q38_DIM, sh_gate_bf16, TT_Q38_DIM * sizeof(uint16_t));

    const bool full_rtr = (router_wfmt != TT_Q38_WFMT_BF16);
    const uint32_t rtr_k = full_rtr ? TT_Q38_DIM : 1280u;
    const uint32_t rtr_tasks = full_rtr ? rtr_s : (rtr_s * 2u);
    const uint32_t raw_hb = (router_wfmt == TT_Q38_WFMT_BFP4)   ? (rtr_k * 9u)
                            : (router_wfmt == TT_Q38_WFMT_BFP8) ? (rtr_k * 17u)
                                                                : (rtr_k * 32u);
    const uint32_t hb = q38bm_rt::align64(raw_hb);
    const uint32_t r_per_ch = (rtr_tasks + 7u) / 8u;
    ld.router_wfmt = router_wfmt;
    ld.router_half_bytes = hb;
    ld.router_dram_addr = rt.alloc_dram_all_ch(r_per_ch * hb);

    std::vector<uint16_t> hbf16(16u * rtr_k);
    std::vector<float> hf32(16u * rtr_k);
    std::vector<uint8_t> pk(raw_hb), rbuf(r_per_ch * hb, 0u);
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        std::fill(rbuf.begin(), rbuf.end(), 0u);
        for (uint32_t t = ch; t < rtr_tasks; t += 8u) {
            const uint32_t s = full_rtr ? t : (t >> 1), half = full_rtr ? 0u : (t & 1u);
            for (uint32_t r = 0u; r < 16u; ++r) {
                std::memcpy(hbf16.data() + r * rtr_k, r33.data() + size_t(s * 16u + r) * TT_Q38_DIM + half * 1280u,
                            rtr_k * 2u);
            }
            if (router_wfmt == TT_Q38_WFMT_BF16) {
                pack_bf16_tensix_rows(hbf16.data(), rtr_k, pk.data());
            } else {
                for (size_t i = 0; i < 16u * rtr_k; ++i)
                    hf32[i] = q38_bf16_to_f32(hbf16[i]);
                if (router_wfmt == TT_Q38_WFMT_BFP4)
                    pack_bfp4_strip(hf32.data(), rtr_k, pk.data());
                else
                    pack_bfp8_qstrip(hf32.data(), rtr_k, pk.data());
            }
            std::memcpy(rbuf.data() + size_t(t >> 3) * hb, pk.data(), raw_hb);
        }
        for (size_t c = 0; c < nc; ++c)
            rt.session().write_dram(c, ch, ld.router_dram_addr, rbuf.data(), rbuf.size());
    }

    ld.sh_gu_wfmt = sh_wfmt;
    const uint32_t sh_gu_raw = (sh_wfmt == TT_Q38_WFMT_BFP4) ? (TT_Q38_DIM * 9u) : (TT_Q38_DIM * 17u);
    ld.sh_gu_strip_bytes = q38bm_rt::align64(sh_gu_raw);
    const uint32_t sh_gu_per_ch = (20u + 7u) / 8u;
    ld.sh_gu_dram_addr = rt.alloc_dram_all_ch(sh_gu_per_ch * ld.sh_gu_strip_bytes);
    std::vector<uint8_t> sgu_g4, sgu_u4;
    if (sh_wfmt == TT_Q38_WFMT_BFP4) {
        q38dec_wt::requant_bfp8_to_bfp4(sh_gate_bfp8, uint32_t(nc) * 10u, TT_Q38_DIM, sgu_g4);
        q38dec_wt::requant_bfp8_to_bfp4(sh_up_bfp8, uint32_t(nc) * 10u, TT_Q38_DIM, sgu_u4);
    }
    const uint8_t *sg_s = (sh_wfmt == TT_Q38_WFMT_BFP4) ? sgu_g4.data() : sh_gate_bfp8;
    const uint8_t *su_s = (sh_wfmt == TT_Q38_WFMT_BFP4) ? sgu_u4.data() : sh_up_bfp8;
    std::vector<uint8_t> sgu_buf(sh_gu_per_ch * ld.sh_gu_strip_bytes, 0u);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(sgu_buf.begin(), sgu_buf.end(), 0u);
            for (uint32_t ss = ch; ss < 20u; ss += 8u) {
                const uint8_t *sp =
                    (ss < 10u) ? (sg_s + (c * 10u + ss) * sh_gu_raw) : (su_s + (c * 10u + (ss - 10u)) * sh_gu_raw);
                std::memcpy(sgu_buf.data() + size_t(ss >> 3) * ld.sh_gu_strip_bytes, sp, sh_gu_raw);
            }
            rt.session().write_dram(c, ch, ld.sh_gu_dram_addr, sgu_buf.data(), sgu_buf.size());
        }
    }

    const uint32_t blocks = 160u / uint32_t(nc), blk_per_ch = (blocks + 7u) / 8u;
    const uint32_t dn_k = uint32_t(nc) * TT_Q38_MOE_INTER_CHIP;
    ld.sh_dn_wfmt = sh_wfmt;
    const uint32_t sh_dn_raw = (sh_wfmt == TT_Q38_WFMT_BFP4) ? (dn_k * 9u) : (dn_k * 17u);
    ld.sh_dn_strip_bytes = q38bm_rt::align64(sh_dn_raw);
    ld.sh_dn_dram_addr = rt.alloc_dram_all_ch(blk_per_ch * ld.sh_dn_strip_bytes);
    std::vector<uint8_t> sdn4;
    if (sh_wfmt == TT_Q38_WFMT_BFP4)
        q38dec_wt::requant_bfp8_to_bfp4(sh_dn_bfp8, 160u, dn_k, sdn4);
    const uint8_t *sdn_s = (sh_wfmt == TT_Q38_WFMT_BFP4) ? sdn4.data() : sh_dn_bfp8;
    std::vector<uint8_t> sdn_buf(blk_per_ch * ld.sh_dn_strip_bytes, 0u);
    for (size_t c = 0; c < nc; ++c) {
        const uint32_t blk0 = uint32_t(c) * blocks;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(sdn_buf.begin(), sdn_buf.end(), 0u);
            for (uint32_t b = ch; b < blocks; b += 8u) {
                std::memcpy(sdn_buf.data() + size_t(b >> 3) * ld.sh_dn_strip_bytes,
                            sdn_s + size_t(blk0 + b) * sh_dn_raw, sh_dn_raw);
            }
            rt.session().write_dram(c, ch, ld.sh_dn_dram_addr, sdn_buf.data(), sdn_buf.size());
        }
    }

    constexpr uint32_t kGuSb = TT_Q38_DIM * 9u, kGuHalfSb = kGuSb / 2u, kPairBytes = 2u * kGuSb;
    const uint32_t gu_full_bytes = num_experts * kPairBytes;
    const uint32_t gu_ch_bytes = gu_full_bytes + num_experts * kGuHalfSb; // exact 57,600 B/expert/ch = 0.00% skew!
    const uint32_t dn_raw = dn_k * 9u, dn_sb = q38bm_rt::align64(dn_raw);
    ld.moe_gu_dram_addr = rt.alloc_dram_all_ch(gu_ch_bytes);
    ld.moe_gu_half_addr = ld.moe_gu_dram_addr + gu_full_bytes;
    ld.moe_dn_dram_addr = rt.alloc_dram_all_ch(num_experts * blk_per_ch * dn_sb);
    const uint32_t src_e_strips = uint32_t(nc) * 20u, src_half = uint32_t(nc) * 10u;
    std::vector<uint8_t> gu_ch(gu_ch_bytes, 0u), dn_ch(num_experts * blk_per_ch * dn_sb, 0u);
    for (size_t c = 0; c < nc; ++c) {
        const uint32_t blk0 = uint32_t(c) * blocks;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(gu_ch.begin(), gu_ch.end(), 0u);
            const uint32_t s_h = 8u + (ch >> 2);
            const uint32_t up_off = (ch & 2u) ? src_half : 0u;
            for (uint32_t e = 0u; e < num_experts; ++e) {
                // Part A: full gate+up pair for strip s = ch (1 pair/expert/channel)
                uint8_t *dst = gu_ch.data() + size_t(e) * kPairBytes;
                std::memcpy(dst, egu_bfp4 + (size_t(e) * src_e_strips + c * 10u + ch) * kGuSb, kGuSb);
                std::memcpy(dst + kGuSb, egu_bfp4 + (size_t(e) * src_e_strips + src_half + c * 10u + ch) * kGuSb,
                            kGuSb);
                // Part B: exact 80-K-tile BFP4 half-strip (1280 B exp + 10240 B mant = 11,520 B) for s=8,9!
                const uint8_t *hsrc = egu_bfp4 + (size_t(e) * src_e_strips + up_off + c * 10u + s_h) * kGuSb;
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
            for (uint32_t e = 0u; e < num_experts; ++e) {
                for (uint32_t b = ch; b < blocks; b += 8u) {
                    std::memcpy(dn_ch.data() + (size_t(e) * blk_per_ch + (b >> 3)) * dn_sb,
                                edn_bfp4 + (size_t(e) * 160u + blk0 + b) * dn_raw, dn_raw);
                }
            }
            rt.session().write_dram(c, ch, ld.moe_dn_dram_addr, dn_ch.data(), dn_ch.size());
        }
    }
}

inline BmPleDesc upload_bm_ple_raw(q38bm_rt::Qwen38BmRuntime &rt, const uint16_t *nk, const uint16_t *nq,
                                   const uint16_t *ncv, const uint16_t *cw, const uint8_t *kp, const uint8_t *vp,
                                   uint32_t max_batch, bool alloc_ckpt) {
    const size_t nc = rt.num_chips();
    BmPleDesc ple{};
    ple.enabled = 1u;
    ple.norm_key_addr = rt.alloc_dram_all_ch(5120u);
    ple.norm_query_addr = rt.alloc_dram_all_ch(5120u);
    ple.norm_conv_addr = rt.alloc_dram_all_ch(5120u);
    ple.conv_w_addr = rt.alloc_dram_all_ch(20480u);
    ple.conv_hist_addr = rt.alloc_dram_all_ch(max_batch * 46080u);
    if (alloc_ckpt)
        ple.ple_ckpt_addr = rt.alloc_dram_all_ch(max_batch * 4u * 46080u);
    std::vector<uint8_t> z_hist(max_batch * 46080u, 0u);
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
            rt.session().write_dram(c, s, ple.conv_hist_addr, z_hist.data(), z_hist.size());
        }
    }
    constexpr uint32_t kSb = TT_Q38_DIM * 17u;
    const uint32_t ks = 640u / uint32_t(nc), vs = 160u / uint32_t(nc);
    const uint32_t kp_ch = (ks + 7u) / 8u, vp_ch = (vs + 7u) / 8u;
    ple.key_proj_addr = rt.alloc_dram_all_ch(kp_ch * kSb);
    ple.val_proj_addr = rt.alloc_dram_all_ch(vp_ch * kSb);
    std::vector<uint8_t> kbuf(kp_ch * kSb, 0u), vbuf(vp_ch * kSb, 0u);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(kbuf.begin(), kbuf.end(), 0u);
            for (uint32_t s = ch; s < ks; s += 8u)
                std::memcpy(kbuf.data() + size_t(s >> 3) * kSb, kp + (c * ks + s) * kSb, kSb);
            rt.session().write_dram(c, ch, ple.key_proj_addr, kbuf.data(), kbuf.size());
            std::fill(vbuf.begin(), vbuf.end(), 0u);
            for (uint32_t s = ch; s < vs; s += 8u)
                std::memcpy(vbuf.data() + size_t(s >> 3) * kSb, vp + (c * vs + s) * kSb, kSb);
            rt.session().write_dram(c, ch, ple.val_proj_addr, vbuf.data(), vbuf.size());
        }
    }
    return ple;
}

inline void upload_bm_lm_head_raw(q38bm_rt::Qwen38BmRuntime &rt, const uint8_t *head_bfp8, uint32_t strips_per_chip,
                                  BmGlobalDesc &gd) {
    const size_t nc = rt.num_chips();
    constexpr uint32_t kSb = TT_Q38_DIM * 17u, kSb4 = TT_Q38_DIM * 9u;
    const uint32_t per_ch = (strips_per_chip + 7u) / 8u;
    gd.lm_head_strips = strips_per_chip;
    gd.lm_head_addr = rt.alloc_dram_all_ch(per_ch * kSb);
    std::vector<uint8_t> buf(per_ch * kSb, 0u);
    for (size_t c = 0; c < nc; ++c) {
        const uint8_t *cb = head_bfp8 + c * strips_per_chip * kSb;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(buf.begin(), buf.end(), 0u);
            for (uint32_t s = ch; s < strips_per_chip; s += 8u)
                std::memcpy(buf.data() + size_t(s >> 3) * kSb, cb + size_t(s) * kSb, kSb);
            rt.session().write_dram(c, ch, gd.lm_head_addr, buf.data(), buf.size());
        }
    }
    gd.lm_head_draft_bfp8_addr = 0u;
    gd.lm_head_draft_addr = 0u;
    if (nc == 4u && strips_per_chip == 3880u) {
        // Hybrid stride-sharded (g_s = s * 4 + c) MTP draft head:
        //   Hot  264 strips/chip in exact BFP8 (tokens 0..16383 & 247808..248319 = 11.5 MB/chip)
        //   Cold 3616 strips/chip in BFP4      (tokens 16384..247807             = 83.3 MB/chip)
        constexpr uint32_t kHotLow = TT_BM_DRAFT_HOT_LOW, kHot = TT_BM_DRAFT_HOT, kCold = TT_BM_DRAFT_COLD;
        constexpr uint32_t kHotPc = (kHot + 7u) / 8u, kColdPc = (kCold + 7u) / 8u;
        gd.lm_head_draft_bfp8_addr = rt.alloc_dram_all_ch(kHotPc * kSb);
        gd.lm_head_draft_addr = rt.alloc_dram_all_ch(kColdPc * kSb4);
        std::vector<uint8_t> cold4;
        q38dec_wt::requant_bfp8_to_bfp4(head_bfp8 + size_t(kHotLow * 4u) * kSb, kCold * 4u, TT_Q38_DIM, cold4);
        std::vector<uint8_t> hb8(kHotPc * kSb, 0u), cb4(kColdPc * kSb4, 0u);
        for (size_t c = 0; c < 4u; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                std::fill(hb8.begin(), hb8.end(), 0u);
                for (uint32_t s = ch; s < kHot; s += 8u) {
                    const uint32_t gs = ((s < kHotLow) ? s : (s + kCold)) * 4u + uint32_t(c);
                    std::memcpy(hb8.data() + size_t(s >> 3) * kSb, head_bfp8 + size_t(gs) * kSb, kSb);
                }
                rt.session().write_dram(c, ch, gd.lm_head_draft_bfp8_addr, hb8.data(), hb8.size());
                std::fill(cb4.begin(), cb4.end(), 0u);
                for (uint32_t s = ch; s < kCold; s += 8u) {
                    const uint32_t loc = s * 4u + uint32_t(c);
                    std::memcpy(cb4.data() + size_t(s >> 3) * kSb4, cold4.data() + size_t(loc) * kSb4, kSb4);
                }
                rt.session().write_dram(c, ch, gd.lm_head_draft_addr, cb4.data(), cb4.size());
            }
        }
    }
    const uint32_t mb = gd.max_batch ? gd.max_batch : TT_BM_MAX_BATCH;
    const uint32_t mask_ch_b = (((strips_per_chip + 7u) / 8u + 31u) & ~31u) * 2u;
    gd.gen_mask_dram_addr = rt.alloc_dram_all_ch(mb * mask_ch_b);
    gd.ctx_mask_dram_addr = rt.alloc_dram_all_ch(mb * mask_ch_b);
    gd.grammar_mask_dram_addr = rt.alloc_dram_all_ch(TT_BM_MAX_ROWS * mask_ch_b);
    gd.top32_dram_addr = rt.alloc_dram_ch0(16384u);
    std::vector<uint8_t> zmask(size_t(TT_BM_MAX_ROWS) * mask_ch_b, 0u);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            rt.session().write_dram(c, ch, gd.gen_mask_dram_addr, zmask.data(), size_t(mb) * mask_ch_b);
            rt.session().write_dram(c, ch, gd.ctx_mask_dram_addr, zmask.data(), size_t(mb) * mask_ch_b);
            rt.session().write_dram(c, ch, gd.grammar_mask_dram_addr, zmask.data(), zmask.size());
        }
    }
}

} // namespace q38bm_wt
