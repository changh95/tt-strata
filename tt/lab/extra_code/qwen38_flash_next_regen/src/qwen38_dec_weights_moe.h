// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// MoE weight uploader (supporting --router-fmt bf16|bfp8|bfp4 and --shexp-fmt bfp8|bfp4)
// and PLE / Global / LM Head weight uploaders for Track 1 `brisc_qwen38_decode`.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen38_dec_weights.h"

namespace q38dec_wt {

// Upload MoE layer into Track 1 decode DRAM layout:
// - router_bf16: [n_exp, 2560] BF16 + sh_gate_bf16: [2560] BF16 -> fused n_exp/16 + 1 strips (33 at E = 512) x 2 K=1280 halves
//   in router_wfmt (Q-L B1b: n_exp = E, a multiple of 64 in 64..512; top_k = K in 1..10; ld.moe_ek = E | K << 16)!
// - num_experts: how many experts' WEIGHT blocks are uploaded (the check tools upload a subset, <= n_exp).
// - sh_gate_bfp8: [40][2560*17], sh_up_bfp8: [40][2560*17], sh_dn_bfp8: [160][640*17] -> uploaded in sh_wfmt!
// - egu_bfp4: [512][80][2560*9] BFP4 -> TP4 10 (gate,up) contiguous 46080 B pairs/expert/chip, ch = (e*10+s)&7!
// - edn_bfp4: [512][160][640*9] BFP4 -> row-sharded 160/nc blocks/chip of K=nc*160 BFP4, ch = blk&7!
inline void upload_dec_moe_raw(q38dec_rt::Qwen38DecRuntime &rt, const uint16_t *router_bf16,
                               const uint16_t *sh_gate_bf16, const uint8_t *sh_gate_bfp8, const uint8_t *sh_up_bfp8,
                               const uint8_t *sh_dn_bfp8, const uint8_t *egu_bfp4, const uint8_t *edn_bfp4,
                               uint32_t router_wfmt, uint32_t sh_wfmt, DecLayerDesc &ld, uint32_t num_experts = 512u,
                               uint32_t n_exp = 512u, uint32_t top_k = 10u) {
    const size_t nc = rt.num_chips();
    if (!q38_moe_ek_valid(n_exp, top_k) || num_experts > n_exp) {
        throw std::runtime_error("upload_dec_moe_raw: bad expert count / top-k");
    }
    ld.moe_ek = q38_pack_moe_ek(n_exp, top_k);

    // 1. Fused rtr_s-strip router + shared_gate (strip n_exp/16 row 0; rtr_s = 33 at E = 512):
    //    BF16: 2 x rtr_s K=1280 halves (40960 B each); BFP8/BFP4: rtr_s FULL K=2560 strips (43520 B / 23040 B -> 0 handoff!).
    const uint32_t rtr_s = (n_exp >> 4) + 1u;
    std::vector<uint16_t> r33_bf16(size_t(rtr_s) * 16u * TT_Q38_DIM, 0u);
    std::memcpy(r33_bf16.data(), router_bf16, size_t(n_exp) * TT_Q38_DIM * sizeof(uint16_t));
    std::memcpy(r33_bf16.data() + size_t(n_exp) * TT_Q38_DIM, sh_gate_bf16, TT_Q38_DIM * sizeof(uint16_t));

    const bool full_rtr = (router_wfmt != TT_Q38_WFMT_BF16);
    const uint32_t rtr_k = full_rtr ? TT_Q38_DIM : 1280u;
    const uint32_t rtr_tasks = full_rtr ? rtr_s : (rtr_s * 2u);
    const uint32_t raw_hb = (router_wfmt == TT_Q38_WFMT_BFP4)   ? (rtr_k * 9u)
                            : (router_wfmt == TT_Q38_WFMT_BFP8) ? (rtr_k * 17u)
                                                                : (rtr_k * 32u);
    const uint32_t hb = q38dec_rt::align64(raw_hb);
    const uint32_t r_per_ch = (rtr_tasks + 7u) / 8u;
    ld.router_wfmt = router_wfmt;
    ld.router_half_bytes = hb;
    ld.router_dram_addr = rt.alloc_dram_all_ch(r_per_ch * hb);

    std::vector<uint16_t> half_bf16(16u * rtr_k);
    std::vector<float> half_f32(16u * rtr_k);
    std::vector<uint8_t> packed_h(raw_hb);
    std::vector<uint8_t> r_ch_buf(r_per_ch * hb, 0u);
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        std::fill(r_ch_buf.begin(), r_ch_buf.end(), 0u);
        for (uint32_t t = ch; t < rtr_tasks; t += 8u) {
            const uint32_t s = full_rtr ? t : (t >> 1);
            const uint32_t half = full_rtr ? 0u : (t & 1u);
            for (uint32_t r = 0u; r < 16u; ++r) {
                std::memcpy(half_bf16.data() + r * rtr_k,
                            r33_bf16.data() + size_t(s * 16u + r) * TT_Q38_DIM + half * 1280u, rtr_k * 2u);
            }
            if (router_wfmt == TT_Q38_WFMT_BF16) {
                pack_bf16_tensix_rows(half_bf16.data(), rtr_k, packed_h.data());
            } else {
                for (size_t i = 0; i < 16u * rtr_k; ++i) {
                    half_f32[i] = q38_bf16_to_f32(half_bf16[i]);
                }
                if (router_wfmt == TT_Q38_WFMT_BFP4) {
                    pack_bfp4_strip(half_f32.data(), rtr_k, packed_h.data());
                } else {
                    pack_bfp8_qstrip(half_f32.data(), rtr_k, packed_h.data());
                }
            }
            std::memcpy(r_ch_buf.data() + size_t(t >> 3) * hb, packed_h.data(), raw_hb);
        }
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_dram(c, ch, ld.router_dram_addr, r_ch_buf.data(), r_ch_buf.size());
        }
    }

    // 2. Shared expert gate_up (20 strips/chip: 10 gate + 10 up, K=2560) & down (160/nc blocks/chip, K=nc*160)!
    ld.sh_gu_wfmt = sh_wfmt;
    const uint32_t sh_gu_raw = (sh_wfmt == TT_Q38_WFMT_BFP4) ? (TT_Q38_DIM * 9u) : (TT_Q38_DIM * 17u);
    ld.sh_gu_strip_bytes = q38dec_rt::align64(sh_gu_raw);
    const uint32_t sh_gu_per_ch = (20u + 7u) / 8u;
    ld.sh_gu_dram_addr = rt.alloc_dram_all_ch(sh_gu_per_ch * ld.sh_gu_strip_bytes);

    std::vector<uint8_t> sgu_bfp4_g, sgu_bfp4_u;
    if (sh_wfmt == TT_Q38_WFMT_BFP4) {
        requant_bfp8_to_bfp4(sh_gate_bfp8, uint32_t(nc) * 10u, TT_Q38_DIM, sgu_bfp4_g);
        requant_bfp8_to_bfp4(sh_up_bfp8, uint32_t(nc) * 10u, TT_Q38_DIM, sgu_bfp4_u);
    }
    const uint8_t *sg_src = (sh_wfmt == TT_Q38_WFMT_BFP4) ? sgu_bfp4_g.data() : sh_gate_bfp8;
    const uint8_t *su_src = (sh_wfmt == TT_Q38_WFMT_BFP4) ? sgu_bfp4_u.data() : sh_up_bfp8;

    std::vector<uint8_t> sgu_buf(sh_gu_per_ch * ld.sh_gu_strip_bytes, 0u);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(sgu_buf.begin(), sgu_buf.end(), 0u);
            for (uint32_t ss = ch; ss < 20u; ss += 8u) {
                const uint8_t *sp =
                    (ss < 10u) ? (sg_src + (c * 10u + ss) * sh_gu_raw) : (su_src + (c * 10u + (ss - 10u)) * sh_gu_raw);
                std::memcpy(sgu_buf.data() + size_t(ss >> 3) * ld.sh_gu_strip_bytes, sp, sh_gu_raw);
            }
            rt.session().write_dram(c, ch, ld.sh_gu_dram_addr, sgu_buf.data(), sgu_buf.size());
        }
    }

    const uint32_t blocks = 160u / uint32_t(nc);
    const uint32_t blk_per_ch = (blocks + 7u) / 8u;
    const uint32_t dn_k = uint32_t(nc) * TT_Q38_MOE_INTER_CHIP;
    ld.sh_dn_wfmt = sh_wfmt;
    const uint32_t sh_dn_raw = (sh_wfmt == TT_Q38_WFMT_BFP4) ? (dn_k * 9u) : (dn_k * 17u);
    ld.sh_dn_strip_bytes = q38dec_rt::align64(sh_dn_raw);
    ld.sh_dn_dram_addr = rt.alloc_dram_all_ch(blk_per_ch * ld.sh_dn_strip_bytes);

    std::vector<uint8_t> sdn_bfp4;
    if (sh_wfmt == TT_Q38_WFMT_BFP4) {
        requant_bfp8_to_bfp4(sh_dn_bfp8, 160u, dn_k, sdn_bfp4);
    }
    const uint8_t *sdn_src = (sh_wfmt == TT_Q38_WFMT_BFP4) ? sdn_bfp4.data() : sh_dn_bfp8;
    std::vector<uint8_t> sdn_buf(blk_per_ch * ld.sh_dn_strip_bytes, 0u);
    for (size_t c = 0; c < nc; ++c) {
        const uint32_t blk0 = uint32_t(c) * blocks;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(sdn_buf.begin(), sdn_buf.end(), 0u);
            for (uint32_t b = ch; b < blocks; b += 8u) {
                std::memcpy(sdn_buf.data() + size_t(b >> 3) * ld.sh_dn_strip_bytes,
                            sdn_src + size_t(blk0 + b) * sh_dn_raw, sh_dn_raw);
            }
            rt.session().write_dram(c, ch, ld.sh_dn_dram_addr, sdn_buf.data(), sdn_buf.size());
        }
    }

    // 3. Routed BFP4 experts:
    //    gate_up: bijective uniform 8-channel mapping ch = ((e&7)*3 + s) & 7, slot = (e>>3)*10 + (s<8 ? (e&7) : s)!
    //    Covers all 8 channel residues uniformly (0 wasted DRAM!) and enables O(10) per-helper assignment!
    //    down: row-sharded blocks = 160/nc per chip, K = dn_k (640 on 4ch -> 5760 B), ch = blk & 7!
    constexpr uint32_t kGuSb = TT_Q38_DIM * 9u;
    constexpr uint32_t kPairBytes = 2u * kGuSb;
    const uint32_t pairs_per_ch = ((num_experts + 7u) / 8u) * 10u;
    const uint32_t dn_raw = dn_k * 9u;
    const uint32_t dn_sb = q38dec_rt::align64(dn_raw);
    ld.moe_gu_dram_addr = rt.alloc_dram_all_ch(pairs_per_ch * kPairBytes);
    ld.moe_dn_dram_addr = rt.alloc_dram_all_ch(num_experts * blk_per_ch * dn_sb);

    const uint32_t src_e_strips = uint32_t(nc) * 20u; // 80 on 4ch, 20 on 1ch
    const uint32_t src_half = uint32_t(nc) * 10u;     // 40 on 4ch, 10 on 1ch
    std::vector<uint8_t> gu_ch(pairs_per_ch * kPairBytes, 0u);
    std::vector<uint8_t> dn_ch(num_experts * blk_per_ch * dn_sb, 0u);
    for (size_t c = 0; c < nc; ++c) {
        const uint32_t blk0 = uint32_t(c) * blocks;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(gu_ch.begin(), gu_ch.end(), 0u);
            for (uint32_t e = 0u; e < num_experts; ++e) {
                const uint32_t r = e & 7u;
                const uint32_t s0 = (ch - r * 3u) & 7u;
                auto store_pair = [&](uint32_t s, uint32_t slot) {
                    const uint32_t g_src_s = uint32_t(c) * 10u + s;
                    const uint32_t u_src_s = src_half + uint32_t(c) * 10u + s;
                    uint8_t *dst = gu_ch.data() + size_t(slot) * kPairBytes;
                    std::memcpy(dst, egu_bfp4 + (size_t(e) * src_e_strips + g_src_s) * kGuSb, kGuSb);
                    std::memcpy(dst + kGuSb, egu_bfp4 + (size_t(e) * src_e_strips + u_src_s) * kGuSb, kGuSb);
                };
                const uint32_t base_slot = (e >> 3) * 10u;
                store_pair(s0, base_slot + r);
                if (s0 == 0u) {
                    store_pair(8u, base_slot + 8u);
                } else if (s0 == 1u) {
                    store_pair(9u, base_slot + 9u);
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

} // namespace q38dec_wt
