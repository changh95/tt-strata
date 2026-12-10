// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Single-Copy Weight Upload Helpers for `Qwen38UnifiedRuntime` (Track 1 + Track 2/4 + Track 3):
// - Zero duplication of the 17.0 GiB/chip BFP4 routed experts, embeddings, LM head, RoPE, or Track 1/2 dense strips!
// - Supports runtime `--router-fmt bfp8|bf16` and `--shexp-fmt bfp4|bfp8`.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "qwen38_dec_weights.h"
#include "qwen38_expert_slots_host.h"
#include "qwen38_math.h"
#include "qwen38_unified_rt.h"
#include "qwen38_weights.h"
#include "requant.h"

namespace q38uni {

inline uint32_t u_align64(uint32_t v) {
    return (v + 63u) & ~63u;
}

// Upload 64-row block matrix for Track 3 `trisc_mm` (BFP8/BFP4/BF16, zero-dequant memcpy from TTQ strips).
inline uint32_t upload_mm64_uni(Qwen38UnifiedRuntime &rt, const std::vector<std::vector<const uint8_t *>> &strip_ptrs,
                                uint32_t cols, uint32_t sf, uint32_t mm_wfmt) {
    const size_t nc = rt.num_chips();
    const uint32_t n_strips = uint32_t(strip_ptrs[0].size());
    const uint32_t n_blocks = (n_strips + 3u) >> 2;
    const uint32_t k_steps = (cols >> 4) / sf;
    const bool is_bfp4 = (mm_wfmt == TT_MM_FMT_BFP4);
    const bool is_bf16 = (mm_wfmt == TT_MM_FMT_BF16);
    const uint32_t tile_dat_b = is_bf16 ? 512u : (is_bfp4 ? 128u : 256u);
    const uint32_t exp_b = is_bf16 ? 0u : (4u * sf * 16u);
    const uint32_t w_bb = is_bf16 ? (sf * 2048u) : (sf * (is_bfp4 ? 576u : 1088u));
    const uint32_t per_ch_nb = (n_blocks + 7u) >> 3;
    const uint32_t dram_addr = rt.alloc_dram_all_ch(per_ch_nb * k_steps * w_bb);
    std::vector<uint8_t> ch_buf(size_t(per_ch_nb) * k_steps * w_bb, 0u);
    const uint32_t src_bpc = is_bf16 ? 32u : (is_bfp4 ? 9u : 17u);
    for (size_t c = 0; c < nc; ++c) {
        const auto &sp_c = strip_ptrs[c];
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(ch_buf.begin(), ch_buf.end(), 0u);
            for (uint32_t nb = ch; nb < n_blocks; nb += 8u) {
                const uint32_t cb = nb >> 3;
                for (uint32_t ks = 0u; ks < k_steps; ++ks) {
                    uint8_t *blk = ch_buf.data() + (size_t(cb) * k_steps + ks) * w_bb;
                    uint8_t *dst_e = blk, *dst_d = blk + exp_b;
                    for (uint32_t f = 0u; f < sf; ++f) {
                        const uint32_t kt = ks * sf + f;
                        const uint32_t chunk_k0 = (kt >> 7) << 7, lt = kt & 127u;
                        const uint32_t ct = std::min(128u, (cols >> 4) - chunk_k0);
                        const size_t ck_off = is_bf16 ? (size_t(kt) * 512u) : (size_t(chunk_k0 << 4) * src_bpc);
                        for (uint32_t fc = 0u; fc < 4u; ++fc) {
                            const uint32_t s = nb * 4u + fc;
                            if (s >= n_strips || sp_c[s] == nullptr) continue;
                            const uint32_t t_idx = f * 4u + fc;
                            if (is_bf16) {
                                std::memcpy(dst_d + t_idx * 512u, sp_c[s] + ck_off, 512u);
                            } else {
                                const uint8_t *ck = sp_c[s] + ck_off;
                                std::memcpy(dst_e + t_idx * 16u, ck + lt * 16u, 16u);
                                std::memcpy(dst_d + t_idx * tile_dat_b, ck + ct * 16u + lt * tile_dat_b, tile_dat_b);
                            }
                        }
                    }
                }
            }
            rt.session().write_dram(c, ch, dram_addr, ch_buf.data(), ch_buf.size());
        }
    }
    return dram_addr;
}

inline uint32_t upload_mm64_rep_uni(Qwen38UnifiedRuntime &rt, const std::vector<const uint8_t *> &strips, uint32_t cols,
                                    uint32_t sf, uint32_t mm_wfmt) {
    return upload_mm64_uni(rt, std::vector<std::vector<const uint8_t *>>(rt.num_chips(), strips), cols, sf, mm_wfmt);
}

inline uint32_t upload_gr_fused_up_uni(Qwen38UnifiedRuntime &rt, const std::vector<const uint8_t *> &up_s) {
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
        for (size_t c = 0; c < nc; ++c) rt.session().write_dram(c, ch, addr, ch_buf.data(), ch_buf.size());
    }
    return addr;
}

// Upload single-copy GR `hc_norm` + Track 1/2 dense strips (`BmGrDesc` == `DecGrDesc`) + optional Track 3 64-row GR!
inline void upload_uni_gr(Qwen38UnifiedRuntime &rt, const TtqFile &ttq, const std::string &pfx, bool has_inj,
                          bool upload_pf, bool fused_pf, BmGrDesc &bm_gr, PfGrDesc &pf_gr) {
    const size_t nc = rt.num_chips();
    const auto *hc = (const uint16_t *)ttq.data(ttq.require(pfx + "hc_norm.weight"));
    const auto *dn = (const uint8_t *)ttq.data(ttq.require(pfx + "input_mix_weight_down.weight"));
    const auto *up = (const uint8_t *)ttq.data(ttq.require(pfx + "input_mix_weight_up.weight"));

    bm_gr = {};
    pf_gr = {};
    const uint32_t hc_addr = rt.alloc_dram_all_ch(TT_Q38_DIM * 2u);
    for (uint32_t s = 0u; s < 4u; ++s)
        for (size_t c = 0; c < nc; ++c)
            rt.session().write_dram(c, s, hc_addr, hc + s * TT_Q38_DIM, TT_Q38_DIM * 2u);
    bm_gr.hc_norm_addr = hc_addr;
    pf_gr.hc_norm_addr = hc_addr;

    std::vector<uint8_t> inj_s;
    if (has_inj) {
        const auto *ij = (const uint16_t *)ttq.data(ttq.require(pfx + "block_inject_weight.weight"));
        std::vector<float> f(16u * 10240u, 0.0f);
        for (uint32_t s = 0u; s < 4u; ++s)
            for (uint32_t k = 0u; k < 10240u; ++k) f[s * 10240u + k] = q38_bf16_to_f32(ij[s * 10240u + k]);
        inj_s.resize(10240u * 17u);
        pack_bfp8_qstrip(f.data(), 10240u, inj_s.data());
    }
    bm_gr.down_strips = has_inj ? 21u : 20u;
    constexpr uint32_t kPartB = 2048u * 17u;
    const uint32_t max_sc = (bm_gr.down_strips + uint32_t(nc) - 1u) / uint32_t(nc);
    const uint32_t ppc = (max_sc * 5u + 7u) / 8u;
    bm_gr.down_dram_addr = rt.alloc_dram_all_ch(ppc * kPartB);
    std::vector<uint8_t> cb(ppc * kPartB, 0u);
    for (size_t c = 0; c < nc; ++c) {
        const uint32_t s0 = (bm_gr.down_strips * uint32_t(c)) / uint32_t(nc);
        const uint32_t s1 = (bm_gr.down_strips * uint32_t(c + 1u)) / uint32_t(nc), scnt = s1 - s0;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(cb.begin(), cb.end(), 0u);
            for (uint32_t t = ch; t < scnt * 5u; t += 8u) {
                const uint32_t part = t / scnt, gs = s0 + (t - part * scnt);
                const uint8_t *src = (gs < 20u) ? (dn + size_t(gs) * 10240u * 17u) : inj_s.data();
                std::memcpy(cb.data() + size_t(t >> 3) * kPartB, src + size_t(part) * kPartB, kPartB);
            }
            rt.session().write_dram(c, ch, bm_gr.down_dram_addr, cb.data(), cb.size());
        }
    }
    constexpr uint32_t kUpSb = 320u * 17u, kUpBlk = 4u * kUpSb;
    const uint32_t blks = 160u / uint32_t(nc), bpc = (blks + 7u) / 8u;
    bm_gr.up_dram_addr = rt.alloc_dram_all_ch(bpc * kUpBlk);
    std::vector<uint8_t> ub(bpc * kUpBlk, 0u);
    for (size_t c = 0; c < nc; ++c)
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(ub.begin(), ub.end(), 0u);
            for (uint32_t b = ch; b < blks; b += 8u)
                for (uint32_t s = 0u; s < 4u; ++s)
                    std::memcpy(ub.data() + size_t(b >> 3) * kUpBlk + s * kUpSb,
                                up + size_t(s * 160u + c * blks + b) * kUpSb, kUpSb);
            rt.session().write_dram(c, ch, bm_gr.up_dram_addr, ub.data(), ub.size());
        }

    if (upload_pf) {
        const uint32_t nb = has_inj ? 6u : 5u;
        pf_gr.down_n_blocks = nb | (fused_pf ? 0x100u : 0u);
        std::vector<const uint8_t *> dn_s(nb * 4u, nullptr), up_s(640u);
        for (uint32_t s = 0u; s < 20u; ++s) dn_s[s] = dn + size_t(s) * 10240u * 17u;
        if (has_inj) dn_s[20] = inj_s.data();
        for (uint32_t s = 0u; s < 640u; ++s) up_s[s] = up + size_t(s) * 320u * 17u;
        pf_gr.down_mm_addr = upload_mm64_rep_uni(rt, dn_s, 10240u, 40u, TT_MM_FMT_BFP8);
        pf_gr.up_mm_addr = fused_pf ? upload_gr_fused_up_uni(rt, up_s)
                                    : upload_mm64_rep_uni(rt, up_s, 320u, 20u, TT_MM_FMT_BFP8);
    }
}

// Upload 2-segment Track 1/2 `out_proj` (shared by Track 1 `out_is_2seg=1` and Track 2) + Track 3 `out_mm_addr`!
inline void upload_uni_out_proj(Qwen38UnifiedRuntime &rt, const uint8_t *o_b, uint32_t chip_k, bool upload_pf,
                                uint32_t &bm_out, uint32_t &pf_out) {
    const size_t nc = rt.num_chips();
    const uint32_t blks = 160u / uint32_t(nc), out_k = uint32_t(nc) * chip_k, hk = out_k / 2u, hb = hk * 17u;
    const uint32_t ot = blks * 2u, opc = (ot + 7u) / 8u;
    bm_out = rt.alloc_dram_all_ch(opc * hb);
    std::vector<uint8_t> ob(opc * hb, 0u), sl(hb);
    for (size_t c = 0; c < nc; ++c)
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(ob.begin(), ob.end(), 0u);
            for (uint32_t t = ch; t < ot; t += 8u) {
                const uint8_t *src = o_b + size_t(c * blks + (t >> 1)) * out_k * 17u;
                if (nc == 4u) {
                    const uint32_t st = hk / 32u, sb = st * 272u;
                    q38wt::slice_strip_cols_contig(src, out_k / 16u, TT_Q38_WFMT_BFP8, (t & 1u) * 2u * st, st, sl.data());
                    q38wt::slice_strip_cols_contig(src, out_k / 16u, TT_Q38_WFMT_BFP8, (t & 1u) * 2u * st + st, st,
                                                   sl.data() + sb);
                } else {
                    q38wt::slice_strip_cols_contig(src, out_k / 16u, TT_Q38_WFMT_BFP8, (t & 1u) * (hk / 16u), hk / 16u,
                                                   sl.data());
                }
                std::memcpy(ob.data() + size_t(t >> 3) * hb, sl.data(), hb);
            }
            rt.session().write_dram(c, ch, bm_out, ob.data(), ob.size());
        }
    pf_out = 0u;
    if (upload_pf) {
        std::vector<std::vector<uint8_t>> o_sl(nc, std::vector<uint8_t>(160u * chip_k * 17u));
        std::vector<std::vector<const uint8_t *>> o_p(nc, std::vector<const uint8_t *>(160u));
        for (size_t c = 0; c < nc; ++c)
            for (uint32_t s = 0u; s < 160u; ++s) {
                uint8_t *dst = o_sl[c].data() + size_t(s) * chip_k * 17u;
                q38wt::slice_strip_cols_contig(o_b + size_t(s) * out_k * 17u, out_k / 16u, TT_Q38_WFMT_BFP8,
                                               uint32_t(c) * (chip_k / 16u), chip_k / 16u, dst);
                o_p[c][s] = dst;
            }
        pf_out = upload_mm64_uni(rt, o_p, chip_k, 16u, TT_MM_FMT_BFP8);
    }
}

// One layer's expert slots for upload_uni_moe (qwen38_expert_slots_host.h).
struct UniMoeSlots {
    uint32_t layer = 0u;
    uint32_t n_experts = TT_Q38_NUM_EXPERTS; // Q-L B1b: the layer's routed-expert count (mlp.gate.weight rows)
    uint32_t n_slots = TT_Q38_NUM_EXPERTS;   // slots in the layer's expert region (resident + spares)
    const uint16_t *placement = nullptr;     // [n_experts]: slot for expert e (TT_Q38_SLOT_MISS = host-only)
    const uint16_t *table = nullptr;         // [n_experts]: slot the device's table names (nullptr: e)
    uint8_t *host_arena_layer[4]{};          // Q-L B2: optional per-chip host arena destination for all n_experts experts
    q38slots::HostExpertLayout host_lay{};   // layout matching host_arena_layer
    uint32_t verify_checked = 0u;            // out: sampled (expert, chip, channel) read-backs
    uint32_t verify_bad = 0u;                // out: of them, the slot the table names did not hold the expert's bytes
};

// The experts upload_uni_moe reads back (Strata's verify_slot): three a layer, spread over the layer's ids.
inline uint32_t uni_moe_verify_expert(uint32_t layer, uint32_t i, uint32_t n_experts = TT_Q38_NUM_EXPERTS) {
    return q38slots::verify_expert_id(layer, i, n_experts);
}

// Upload single-copy MoE (48L or L48 MTP): Track 2 0%-skew BFP4 routed experts + Track 1/2 & Track 3 router/shexp!
inline void upload_uni_moe(Qwen38UnifiedRuntime &rt, const TtqFile &ttq, const std::string &pfx, uint32_t router_wfmt,
                           uint32_t sh_wfmt, bool upload_pf, BmLayerDesc &bl, PfLayerDesc &pl, UniMoeSlots &slots) {
    const size_t nc = rt.num_chips();
    const auto *gw = (const uint16_t *)ttq.data(ttq.require(pfx + "mlp.gate.weight"));
    const auto *sgw = (const uint16_t *)ttq.data(ttq.require(pfx + "mlp.shared_expert_gate.weight"));
    const auto *rsg = (const uint8_t *)ttq.data(ttq.require(pfx + "mlp.shared_expert.gate_proj.weight"));
    const auto *rsu = (const uint8_t *)ttq.data(ttq.require(pfx + "mlp.shared_expert.up_proj.weight"));
    const auto *rsd = (const uint8_t *)ttq.data(ttq.require(pfx + "mlp.shared_expert.down_proj.weight"));
    const TtqRecord &egu_rec = ttq.require(pfx + "mlp.experts.gate_up_proj");
    const TtqRecord &edn_rec = ttq.require(pfx + "mlp.experts.down_proj");
    const auto *egu = (const uint8_t *)ttq.data(egu_rec);
    const auto *edn = (const uint8_t *)ttq.data(edn_rec);

    // Q-L B1b: the layer's expert count E (a multiple of 64 in 64..512) from the router's rows; the experts' records must agree.
    const uint32_t n_exp = slots.n_experts;
    const TtqRecord &gw_rec = ttq.require(pfx + "mlp.gate.weight");
    if (!q38_moe_ek_valid(n_exp, 1u) || gw_rec.rank != 2u || gw_rec.shape[0] != n_exp || gw_rec.shape[1] != TT_Q38_DIM ||
        egu_rec.rank != 3u || egu_rec.shape[0] != n_exp || edn_rec.rank != 3u || edn_rec.shape[0] != n_exp) {
        throw std::runtime_error("upload_uni_moe: " + pfx + ": expert count " + std::to_string(n_exp) +
                                 " is not a multiple of 64 in 64..512 or does not match mlp.gate.weight / mlp.experts.*");
    }

    // 1. Router (bfp8 default or bf16): E/16 strips of 16 router rows, then one strip whose row 0 is the shared-expert gate
    //    (rtr_s = E/16 + 1 strips; 33 at E = 512). BF16 splits every strip into two K = 1280 halves (2 x rtr_s tasks).
    //    Task t sits on DRAM channel t & 7 at slot t >> 3 (router_half_bytes a slot).
    if (router_wfmt != TT_Q38_WFMT_BFP8 && router_wfmt != TT_Q38_WFMT_BF16) {
        throw std::runtime_error("upload_uni_moe: unsupported router_wfmt (expected bfp8 or bf16)");
    }
    const uint32_t n_exp_s = n_exp >> 4, rtr_s = n_exp_s + 1u;
    std::vector<uint16_t> r33(size_t(rtr_s) * 16u * TT_Q38_DIM, 0u);
    std::memcpy(r33.data(), gw, size_t(n_exp) * TT_Q38_DIM * 2u);
    std::memcpy(r33.data() + size_t(n_exp) * TT_Q38_DIM, sgw, TT_Q38_DIM * 2u);
    const bool full_rtr = (router_wfmt != TT_Q38_WFMT_BF16);
    const uint32_t rtr_k = full_rtr ? TT_Q38_DIM : 1280u, rtr_tasks = full_rtr ? rtr_s : (rtr_s * 2u);
    const uint32_t raw_hb = full_rtr ? (rtr_k * 17u) : (rtr_k * 32u), hb = u_align64(raw_hb);
    const uint32_t rpc = (rtr_tasks + 7u) / 8u;
    bl.router_wfmt = router_wfmt;
    bl.router_half_bytes = hb;
    bl.router_dram_addr = rt.alloc_dram_all_ch(rpc * hb);
    std::vector<uint8_t> rcb(rpc * hb, 0u), pk(raw_hb);
    std::vector<uint16_t> hbf(16u * rtr_k);
    std::vector<float> hf(16u * rtr_k);
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        std::fill(rcb.begin(), rcb.end(), 0u);
        for (uint32_t t = ch; t < rtr_tasks; t += 8u) {
            const uint32_t s = full_rtr ? t : (t >> 1), half = full_rtr ? 0u : (t & 1u);
            for (uint32_t r = 0u; r < 16u; ++r)
                std::memcpy(hbf.data() + r * rtr_k, r33.data() + size_t(s * 16u + r) * TT_Q38_DIM + half * 1280u,
                            rtr_k * 2u);
            if (!full_rtr) pack_bf16_tensix_rows(hbf.data(), rtr_k, pk.data());
            else {
                for (size_t i = 0; i < 16u * rtr_k; ++i) hf[i] = q38_bf16_to_f32(hbf[i]);
                pack_bfp8_qstrip(hf.data(), rtr_k, pk.data());
            }
            std::memcpy(rcb.data() + size_t(t >> 3) * hb, pk.data(), raw_hb);
        }
        for (size_t c = 0; c < nc; ++c) rt.session().write_dram(c, ch, bl.router_dram_addr, rcb.data(), rcb.size());
    }
    if (upload_pf) {
        // Track 3: rtr_nb = E/64 + 1 N-blocks of 4 strips (9 at E = 512), the strips past rtr_s left zero.
        const uint32_t pf_fmt = full_rtr ? TT_MM_FMT_BFP8 : TT_MM_FMT_BF16;
        const uint32_t sb = full_rtr ? (TT_Q38_DIM * 17u) : (TT_Q38_DIM * 32u);
        const uint32_t rtr_nb = (n_exp >> 6) + 1u;
        std::vector<uint8_t> r33_pk(size_t(rtr_s) * sb);
        std::vector<const uint8_t *> r33_p(rtr_nb * 4u, nullptr);
        std::vector<float> fr(16u * TT_Q38_DIM);
        for (uint32_t s = 0u; s < rtr_s; ++s) {
            if (!full_rtr) pack_bf16_tensix_rows(r33.data() + size_t(s) * 16u * TT_Q38_DIM, TT_Q38_DIM, r33_pk.data() + size_t(s) * sb);
            else {
                for (size_t i = 0; i < 16u * TT_Q38_DIM; ++i) fr[i] = q38_bf16_to_f32(r33[size_t(s) * 16u * TT_Q38_DIM + i]);
                pack_bfp8_qstrip(fr.data(), TT_Q38_DIM, r33_pk.data() + size_t(s) * sb);
            }
            r33_p[s] = r33_pk.data() + size_t(s) * sb;
        }
        pl.router_wfmt = pf_fmt;
        pl.router_mm_addr = upload_mm64_rep_uni(rt, r33_p, TT_Q38_DIM, full_rtr ? 16u : 8u, pf_fmt);
    }

    // 2. Shared expert (bfp4 default or bfp8)
    const bool sh4 = (sh_wfmt == TT_Q38_WFMT_BFP4);
    const uint32_t blks = 160u / uint32_t(nc), bpc = (blks + 7u) / 8u, dn_k = uint32_t(nc) * TT_Q38_MOE_INTER_CHIP;
    const uint32_t gu_raw = sh4 ? (TT_Q38_DIM * 9u) : (TT_Q38_DIM * 17u), dn_raw_sh = sh4 ? (dn_k * 9u) : (dn_k * 17u);
    std::vector<uint8_t> g4, u4, d4;
    if (sh4) {
        q38dec_wt::requant_bfp8_to_bfp4(rsg, uint32_t(nc) * 10u, TT_Q38_DIM, g4);
        q38dec_wt::requant_bfp8_to_bfp4(rsu, uint32_t(nc) * 10u, TT_Q38_DIM, u4);
        q38dec_wt::requant_bfp8_to_bfp4(rsd, 160u, dn_k, d4);
    }
    const uint8_t *sg_s = sh4 ? g4.data() : rsg, *su_s = sh4 ? u4.data() : rsu, *sd_s = sh4 ? d4.data() : rsd;
    bl.sh_gu_wfmt = bl.sh_dn_wfmt = sh_wfmt;
    bl.sh_gu_strip_bytes = u_align64(gu_raw);
    bl.sh_dn_strip_bytes = u_align64(dn_raw_sh);
    bl.sh_gu_dram_addr = rt.alloc_dram_all_ch(((20u + 7u) / 8u) * bl.sh_gu_strip_bytes);
    bl.sh_dn_dram_addr = rt.alloc_dram_all_ch(bpc * bl.sh_dn_strip_bytes);
    std::vector<uint8_t> sgb(((20u + 7u) / 8u) * bl.sh_gu_strip_bytes, 0u), sdb(bpc * bl.sh_dn_strip_bytes, 0u);
    for (size_t c = 0; c < nc; ++c)
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(sgb.begin(), sgb.end(), 0u);
            for (uint32_t ss = ch; ss < 20u; ss += 8u) {
                const uint8_t *sp = (ss < 10u) ? (sg_s + (c * 10u + ss) * gu_raw) : (su_s + (c * 10u + ss - 10u) * gu_raw);
                std::memcpy(sgb.data() + size_t(ss >> 3) * bl.sh_gu_strip_bytes, sp, gu_raw);
            }
            rt.session().write_dram(c, ch, bl.sh_gu_dram_addr, sgb.data(), sgb.size());
            std::fill(sdb.begin(), sdb.end(), 0u);
            for (uint32_t b = ch; b < blks; b += 8u)
                std::memcpy(sdb.data() + size_t(b >> 3) * bl.sh_dn_strip_bytes, sd_s + size_t(c * blks + b) * dn_raw_sh,
                            dn_raw_sh);
            rt.session().write_dram(c, ch, bl.sh_dn_dram_addr, sdb.data(), sdb.size());
        }
    if (upload_pf) {
        const uint32_t sh_mm = sh4 ? TT_MM_FMT_BFP4 : TT_MM_FMT_BFP8;
        std::vector<std::vector<const uint8_t *>> sgp(nc, std::vector<const uint8_t *>(20u)),
            sdp(nc, std::vector<const uint8_t *>(blks));
        for (size_t c = 0; c < nc; ++c) {
            for (uint32_t s = 0u; s < 10u; ++s) {
                sgp[c][s] = sg_s + size_t(c * 10u + s) * gu_raw;
                sgp[c][10u + s] = su_s + size_t(c * 10u + s) * gu_raw;
            }
            for (uint32_t b = 0u; b < blks; ++b) sdp[c][b] = sd_s + size_t(c * blks + b) * dn_raw_sh;
        }
        pl.sh_wfmt = sh_mm;
        pl.sh_gu_mm_addr = upload_mm64_uni(rt, sgp, TT_Q38_DIM, 16u, sh_mm);
        pl.sh_dn_mm_addr = upload_mm64_uni(rt, sdp, dn_k, 10u, sh_mm);
    }

    // 3. SINGLE-COPY BFP4 routed experts (shared verbatim by Track 1, Track 2/4, AND Track 3!)
    //    Expert e's bytes go to slot placement[e] of a region of n_slots slots (qwen38_expert_slots_host.h SlotLayout).
    //    When Q-L B2 host_arena_layer is provided, all 512 experts are packed once into host RAM (4 chips in parallel)
    //    and only resident slots (placement[e] != TT_Q38_SLOT_MISS) are copied into GDDR6!
    constexpr uint32_t kGuSb = TT_Q38_DIM * 9u, kGuHalf = kGuSb / 2u, kPairB = 2u * kGuSb;
    const uint32_t dn_raw = dn_k * 9u, dn_sb = u_align64(dn_raw);
    if (slots.n_slots < n_exp || slots.n_slots > TT_Q38_SLOT_MASK + 1u) {
        // (n_slots < n_exp only with a budgeted host tier: every expert then has a host copy and only resident ones a slot)
        if (slots.n_slots == 0u || slots.n_slots > TT_Q38_SLOT_MASK + 1u || slots.host_arena_layer[0] == nullptr)
            throw std::runtime_error("upload_uni_moe: bad slot count");
    }
    const q38slots::SlotLayout lay{slots.n_slots, bpc, dn_sb};
    static_assert(q38slots::SlotLayout::kPairBytes == kPairB && q38slots::SlotLayout::kHalfBytes == kGuHalf);
    const uint32_t gu_full_b = uint32_t(lay.half_off(0u)), gu_ch_b = uint32_t(lay.gu_region_bytes());
    const uint32_t dn_ch_b = uint32_t(lay.dn_region_bytes());
    auto place = [&](uint32_t e) { return slots.placement ? uint32_t(slots.placement[e]) : e; };
    bl.moe_gu_dram_addr = rt.alloc_dram_all_ch(gu_ch_b);
    bl.moe_gu_half_addr = bl.moe_gu_dram_addr + gu_full_b;
    bl.moe_dn_dram_addr = rt.alloc_dram_all_ch(dn_ch_b);
    pl.moe_gu_dram_addr = bl.moe_gu_dram_addr;
    pl.moe_gu_half_addr = bl.moe_gu_half_addr;
    pl.moe_dn_dram_addr = bl.moe_dn_dram_addr;

    const bool fill_host = (slots.host_arena_layer[0] != nullptr);
    if (fill_host) {
        if (nc > 1u) {
            std::vector<std::thread> ths;
            ths.reserve(nc);
            for (size_t c = 0u; c < nc; ++c) {
                ths.emplace_back([&, c]() {
                    q38slots::fill_host_expert_quarter(slots.host_lay, n_exp, egu, edn, uint32_t(nc), uint32_t(c),
                                                       dn_raw, slots.host_arena_layer[c]);
                });
            }
            for (auto &t : ths) t.join();
        } else {
            q38slots::fill_host_expert_quarter(slots.host_lay, n_exp, egu, edn, uint32_t(nc), 0u, dn_raw,
                                               slots.host_arena_layer[0]);
        }
        // Evict this layer's ~1.35 GiB .ttq expert tensors from page cache immediately so cgroup memory stays
        // bounded (~95 GiB vs 249 GiB) and avoids synchronous THP compaction / systemd-oomd PSI stalls.
        ttq.drop_record_cache(egu_rec);
        ttq.drop_record_cache(edn_rec);
    }

    // Choose up to 3 distinct resident experts for sampled read-back verification (skipping MISS entries).
    uint32_t verify_e[3]{};
    uint32_t n_verify = 0u;
    for (uint32_t i = 0u; i < 3u; ++i) {
        const uint32_t start = uni_moe_verify_expert(slots.layer, i, n_exp);
        for (uint32_t off = 0u; off < n_exp; ++off) {
            const uint32_t cand = (start + off) % n_exp;
            const uint32_t ts = slots.table ? uint32_t(slots.table[cand]) : cand;
            if ((ts & TT_Q38_SLOT_MISS) != 0u) continue;
            bool dup = false;
            for (uint32_t k = 0u; k < n_verify; ++k) dup = dup || (verify_e[k] == cand);
            if (!dup) {
                verify_e[n_verify++] = cand;
                break;
            }
        }
    }

    std::vector<uint8_t> guc(gu_ch_b, 0u), dnc(dn_ch_b, 0u), rb;
    const uint64_t h_stride = slots.host_lay.exp_stride();
    const uint32_t dn_piece_b = bpc * dn_sb;
    for (size_t c = 0; c < nc; ++c)
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            if (fill_host) {
                std::fill(guc.begin(), guc.end(), 0u);
                std::fill(dnc.begin(), dnc.end(), 0u);
                const uint8_t *h_base = slots.host_arena_layer[c];
                for (uint32_t e = 0u; e < n_exp; ++e) {
                    const uint32_t raw = place(e);
                    if (raw & TT_Q38_SLOT_MISS) continue;
                    const uint32_t s = raw & TT_Q38_SLOT_MASK;
                    if (s >= lay.n_slots) throw std::runtime_error("upload_uni_moe: slot out of range");
                    const uint8_t *eb = h_base + uint64_t(e) * h_stride;
                    std::memcpy(guc.data() + lay.pair_off(s), eb + slots.host_lay.pair_off(ch), kPairB);
                    std::memcpy(guc.data() + lay.half_off(s), eb + slots.host_lay.half_off(ch), kGuHalf);
                    std::memcpy(dnc.data() + lay.dn_off(s, ch), eb + slots.host_lay.dn_ch_off(ch), dn_piece_b);
                }
            } else {
                q38slots::fill_expert_channel(lay, n_exp, slots.placement, egu, edn, uint32_t(nc), uint32_t(c), ch,
                                              dn_raw, guc, dnc);
            }
            rt.session().write_dram(c, ch, bl.moe_gu_dram_addr, guc.data(), guc.size());
            rt.session().write_dram(c, ch, bl.moe_dn_dram_addr, dnc.data(), dnc.size());
            // Read back the slot the table names for sampled resident experts (Strata's verify_slot).
            for (uint32_t i = 0u; i < n_verify; ++i) {
                const uint32_t e = verify_e[i];
                const uint32_t ts = slots.table ? uint32_t(slots.table[e]) : e, ps = place(e);
                if (ts >= slots.n_slots || (ps & TT_Q38_SLOT_MISS) != 0u || ps >= slots.n_slots)
                    throw std::runtime_error("upload_uni_moe: slot out of range");
                bool same = true;
                auto check = [&](uint32_t dram_addr, uint64_t dev_off, const uint8_t *want, size_t n) {
                    rb.resize(n);
                    rt.session().read_dram(c, ch, dram_addr + dev_off, rb.data(), n);
                    same = same && std::memcmp(rb.data(), want, n) == 0;
                };
                check(bl.moe_gu_dram_addr, lay.pair_off(ts), guc.data() + lay.pair_off(ps), kPairB);
                check(bl.moe_gu_dram_addr, lay.half_off(ts), guc.data() + lay.half_off(ps), kGuHalf);
                check(bl.moe_dn_dram_addr, lay.dn_off(ts, ch), dnc.data() + lay.dn_off(ps, ch), size_t(bpc) * dn_sb);
                ++slots.verify_checked;
                slots.verify_bad += same ? 0u : 1u;
            }
        }
}

} // namespace q38uni
