// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Final-Token Handoff, Term GR + 120-Core BFP8 LM Head, and Layer-48 MTP Input Fusion (`src/qwen38_pf_mtp.h`):
// - `pf_save_handoff_hres`: replicates final token's FP32 `H_res[0..3][2560]` to `gd.handoff_hres_addr` on all chips
// - `pf_run_term_gr_and_lm_head`: runs `term_gr` on the last valid token + 120-core BFP8 LM Head (`3880` strips/chip)
//   + 4-chip argmax -> `top1_tok` (and optional full logits dump for exact KLD check!)
// - `pf_run_mtp_input_fusion`: exact 4-stream MTP fusion (global 10240-wide RMSNorm on `H_res[0..valid_len-2]` +
//   2560-wide RMSNorm on `emb[1..valid_len-1]` -> `trisc_mm` `fc_hid` + `fc_emb` -> `H_res_mtp` for Layer-48 QSA+MoE!)
#pragma once

#include "qwen38_pf_moe_full.h"
#include "qwen38_pf_ple.h"
#include "qwen38_pf_qsa.h"

namespace q38pf {

// Save final valid token's FP32 `H_res[0..3][2560]` into `gd.handoff_hres_addr` (replicated on all 4 chips!).
[[gnu::noinline, gnu::optimize("Os")]] static void pf_save_handoff_hres(const PfGlobalDesc &gd, const PfScratchDesc &sc, uint32_t seq_len,
                                                   uint32_t valid_len) {
    if (gd.handoff_hres_addr == 0u || valid_len == 0u)
        return;
    const uint32_t nc = g_cfg.num_chips, t_loc = seq_len / nc;
    const uint32_t c_per_seg = g_pack.active ? (nc / g_pack.n_segs) : nc;
    const uint32_t seg_u = g_pack.active ? (g_cfg.chip_idx / c_per_seg) : 0u;
    const bool is_my_last =
        g_pack.active ? ((g_cfg.chip_idx % c_per_seg) == c_per_seg - 1u) : (g_cfg.chip_idx == (valid_len - 1u) / t_loc);
    const uint32_t last_tl = g_pack.active ? (t_loc - 1u) : ((valid_len - 1u) - g_cfg.chip_idx * t_loc);
    constexpr uint32_t kStreamB = kGrHresRowBytes; // 10,240 B = 160 * 64 B (64B aligned!)
    const uint32_t stage_dram = sc.aux_work_addr;

    if (g_cfg.is_root && is_my_last) {
        const uint32_t buf = TT_PF_L1_ARENA_ADDR;
        const uint32_t bf_buf = TT_PF_L1_ARENA_ADDR + 0x04000u; // 5120 B BF16 row
        const uint32_t stg = TT_PF_L1_ARENA_ADDR + 0x06000u;    // 8 x 64 B = 512 B 64B-aligned staging
        const uint32_t lgm = last_tl >> 6, lr = last_tl & 63u, lch = lgm & 7u;
        const uint32_t lr_al = (lr & ~1u) * 32u, lr_sh = (lr & 1u) * 32u;
        const uint32_t dst_h = gd.handoff_hres_addr + (g_pack.active ? g_pack.uslot[seg_u] * kStreamB : 0u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            for (uint32_t f0 = 0u; f0 < 160u; f0 += 8u) {
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t f = f0 + j, gn = f >> 2, fc = f & 3u;
                    noc_read_async(g_cfg.dram_noc0[lch],
                                   sc.hres_addr + pf_hres_blk_off(s, lgm, gn) + fc * 2048u + lr_al, stg + j * 64u, 64u,
                                   ID_AUX0, j & 3u);
                }
                noc_wait_id(NOC0_BASE, ID_AUX0);
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const auto *sp = (const uint32_t *)(stg + j * 64u + lr_sh);
                    auto *dp = (uint32_t *)(bf_buf + (f0 + j) * 32u);
                    for (uint32_t u = 0u; u < 8u; ++u) dp[u] = sp[u];
                }
            }
            const auto *bf = (const uint16_t *)bf_buf;
            auto *fp = (float *)buf;
            for (uint32_t d = 0u; d < TT_Q38_DIM; ++d) fp[d] = q38_bf16_to_f32(bf[d]);
            FENCE_L1();
            noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[s], stage_dram + g_cfg.chip_idx * kStreamB, buf, kStreamB,
                                 ID_OUT_WR, 0u);
            noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[s], dst_h, buf, kStreamB, ID_OUT_WR, 0u);
            noc_wait_id(NOC1_BASE, ID_OUT_WR);
        }
    }
    pf_sync_chip();
    if (nc > 1u) {
        pf_eth_dram8_sync(stage_dram + g_cfg.chip_idx * kStreamB, stage_dram, kStreamB, false);
        if (g_cfg.is_root) {
            const uint32_t buf = TT_PF_L1_ARENA_ADDR;
            const uint32_t n_u = g_pack.active ? g_pack.n_segs : 1u;
            for (uint32_t u = 0u; u < n_u; ++u) {
                const uint32_t lc = g_pack.active ? ((u + 1u) * c_per_seg - 1u) : ((valid_len - 1u) / t_loc);
                if (g_cfg.chip_idx == lc) continue;
                const uint32_t dst_h = gd.handoff_hres_addr + (g_pack.active ? g_pack.uslot[u] * kStreamB : 0u);
                for (uint32_t s = 0u; s < 4u; ++s) {
                    noc_read_sync(g_cfg.dram_noc0[s], stage_dram + lc * kStreamB, buf, kStreamB);
                    noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[s], dst_h, buf, kStreamB, ID_OUT_WR, 0u);
                    noc_wait_id(NOC1_BASE, ID_OUT_WR);
                }
            }
        }
        pf_sync_chip();
    }
}

// Run Terminal GR on the final valid token (using `pf_run_gr_step` on `seq_len`? No: reuse `pf_run_gr_step` or run
// single-token `term_gr` + 120-core BFP8 LM Head (`3880` strips/chip) -> exact `top1_tok` & optional logits dump!).
[[gnu::noinline, gnu::optimize("Os")]] static int32_t pf_run_term_gr_and_lm_head(const PfGlobalDesc &gd, const PfScratchDesc &sc,
                                                            uint32_t seq_len, uint32_t valid_len, bool dump_logits) {
    if (valid_len == 0u) return 0;
    // 1. Run `term_gr` via `pf_run_gr_step` (final layer MoE output ALREADY written into H_res by caller, or done here)
    //    to produce replicated `x_act_addr` for all tokens -> extract final token `t_last = valid_len - 1` into L1!
    pf_run_gr_step(gd.term_gr, sc, seq_len, valid_len, false, false, false, 0u, 0u);

    const uint32_t nc = g_cfg.num_chips, w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t t_loc = seq_len / nc, sm = t_loc >> 6, ch_slots = (sm + 7u) >> 3;
    const uint32_t x_ch_sh = ch_slots * 40u * TT_MM_BF16_BLOCK_BYTES;
    const uint32_t t_last = valid_len - 1u;
    const uint32_t lc = t_last / t_loc, ltl = t_last - lc * t_loc, lgm = ltl >> 6, lr = ltl & 63u;

    const uint32_t x_row_l1 = TT_PF_L1_ARENA_ADDR;           // 5120 B BF16 final token hidden vector
    const uint32_t x_f32_l1 = TT_PF_L1_ARENA_ADDR + 0x02000u;// 10240 B FP32 (for fast dot / BFP8 MVMUL!)
    const uint32_t x_tmp = TT_PF_L1_ARENA_ADDR + 0x05000u;
    if (g_cfg.is_root) {
        const uint32_t r_ev = lr & ~1u, r_sel = lr & 1u;
        const uint32_t base = sc.x_act_addr + lc * x_ch_sh + (lgm >> 3) * (40u * TT_MM_BF16_BLOCK_BYTES);
        uint32_t infl = 0u;
        for (uint32_t f = 0u; f < 160u; ++f) {
            const uint32_t gn = f >> 2, fc = f & 3u;
            noc_read_async(g_cfg.dram_noc0[lgm & 7u], base + gn * 8192u + (fc * 64u + r_ev) * 32u, x_tmp + f * 64u, 64u,
                           ID_AUX0, 0u);
            if (++infl == 8u) {
                noc_wait_id(NOC0_BASE, ID_AUX0);
                infl = 0u;
            }
        }
        noc_wait_id(NOC0_BASE, ID_AUX0);
        for (uint32_t f = 0u; f < 160u; ++f) {
            const auto *sp = (const uint32_t *)(x_tmp + f * 64u + r_sel * 32u);
            auto *dp = (uint32_t *)(x_row_l1 + f * 32u);
            for (uint32_t u = 0u; u < 8u; ++u)
                dp[u] = sp[u];
        }
        mcast_all(x_row_l1, x_row_l1, 5120u);
    }
    pf_sync_chip();

    // 2. 120-core Row1-Broadcast BFP8 LoFi `lm_head` (`3880` strips/chip, 43520 B/strip, ch = s & 7)!
    // Pack `x_row_l1` into `[160 K-tiles][4 rows x 16 BF16]` (`x_tile_l1` = 20 KB) for Row1-broadcast MVMUL!
    const uint32_t x_tile = TT_PF_L1_ARENA_ADDR + 0x06000u; // 160 x 128 B = 20 KB (Row1 bcast x4 rows)
    const uint32_t w_stg0 = TT_PF_L1_ARENA_ADDR + 0x10000u; // 43,520 B
    const uint32_t w_stg1 = TT_PF_L1_ARENA_ADDR + 0x1C000u; // 43,520 B
    const uint32_t out_l1 = TT_PF_L1_ARENA_ADDR + 0x28000u; // 512 B (8 rows x 16 F32 -> row 0 has 16 logits!)
    const uint32_t arg_l1 = TT_PF_L1_ARENA_ADDR + 0x29000u; // Root collects 120 x 16 B local argmaxes!
    (void)x_f32_l1;

    for (uint32_t k = 0u; k < 160u; ++k) {
        const auto *sp = (const uint32_t *)(x_row_l1 + k * 32u);
        auto *dp = (uint32_t *)(x_tile + k * 128u);
        for (uint32_t u = 0u; u < 8u; ++u)
            dp[u] = sp[u];
        for (uint32_t u = 8u; u < 32u; ++u)
            dp[u] = 0u;
    }
    FENCE_L1();

    // Configure Tensix ONCE for 4-tile BFP8 Row1-Broadcast MVMUL -> FP32 pack!
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    g_brisc_tensix_dirty = true;
    const uint32_t bfp8 = uint32_t(DataFormat::BFP8);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    cfg(1u, (bfp8 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(18u, 1u);
    cfg(68u, 0u);
    cfg(70u, 0x00000001u);
    cfg(71u, 0u);
    cfg(12u, 64u << 16);
    cfg(13u, 0u);
    cfg(2u, 0u);
    cfg(20u, 0u);
    cfg(24u, 0x0000FFFFu);
    cfg(28u, 0x00000100u);
    cfg(50u, 0x00000100u);
    cfg(56u, 0x00100000u);
    cfg(59u, 0x00000100u);
    cfg(64u, (16u << 16) | 0x10u | bfp8);
    cfg(72u, bfp8 | (1u << 8)); // BFP8 weight transpose!
    cfg(73u, 0x03u);
    cfg(84u, 0x00400040u);
    cfg(86u, (16u << 16) | 16u);
    cfg(92u, 0u);
    cfg(112u, (64u << 16) | 0x10u | bf16);
    cfg(113u, 0x00000008u);
    cfg(120u, bf16);
    cfg(121u, 0x03u);
    set_base_cfg(L1Base::Unpack1, x_tile);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack1) * 4u);
    FENCE();
    TTI_SETC16(5u, 4u);
    TTI_SETC16(18u, 0x4010u); // AddrMod6: SrcA += 16, SrcB = CR
    TTI_SETC16(34u, 0x0000u);
    TTI_SETC16(19u, 0x8080u);
    TTI_SETC16(35u, 0x8000u);
    TTI_SETC16(37u, 0u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0820u);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_SETADCXX(1u, 1023u, 0u));
    TTI_SETADCXX(2u, 63u, 0u);
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    constexpr uint32_t kSb8 = TT_Q38_DIM * 17u; // 43,520 B
    const uint32_t n_strips = gd.lm_head_strips;
    const uint32_t vocab_base = g_cfg.chip_idx * n_strips * 16u;
    float best_v = -1e30f;
    uint32_t best_id = 0u;

    const uint32_t s0_first = w;
    if (s0_first < n_strips) {
        noc_read_chunked(g_cfg.dram_noc0[s0_first & 7u], gd.lm_head_addr + (s0_first >> 3) * kSb8, w_stg0, kSb8, 0u,
                         w & 3u);
    }
    uint32_t iter = 0u;
    for (uint32_t s = w; s < n_strips; s += nw, ++iter) {
        const uint32_t slot = iter & 1u;
        const uint32_t cur_w = slot ? w_stg1 : w_stg0;
        const uint32_t ns = s + nw;
        if (ns < n_strips) {
            if (iter >= 1u)
                wait_tensix(WAIT_UNPACK0);
            noc_read_chunked(g_cfg.dram_noc0[ns & 7u], gd.lm_head_addr + (ns >> 3) * kSb8, slot ? w_stg0 : w_stg1, kSb8,
                             slot ^ 1u, w & 3u);
        }
        noc_wait_id(NOC0_BASE, slot);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_STALLWAIT(STALL_MATH, WAIT_PACK);
        TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
        TTI_STALLWAIT(1u, WAIT_UNPACK1);
        TTI_SETADC(2u, 0u, 1u, 0u);
        for (uint32_t k0 = 0u; k0 < 160u; k0 += 128u) {
            const uint32_t ct = (160u - k0 < 128u) ? (160u - k0) : 128u;
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SETDMAREG(0u, 16u, 0u, 0u));
            tensix_instruction(TT_OP_SETDMAREG(0u, ct, 0u, 1u));
            tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
            pf_set_base_pipelined(L1Base::Unpack0, cur_w + k0 * 272u);
            TTI_NOP; TTI_NOP; TTI_NOP;
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
            for (uint32_t lk = 0u; lk < ct; lk += 4u) {
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                for (uint32_t j = 0u; j < 4u; ++j) {
                    TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    if (j < 3u)
                        TTI_MVMUL(2u, 1u, 6u, 0u);
                    else
                        TTI_MVMUL(3u, 1u, 7u, 0u);
                }
            }
        }
        tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_PACK));
        pf_set_base_pipelined(L1Base::Pack, out_l1);
        TTI_NOP; TTI_NOP; TTI_NOP;
        TTI_SETADC(4u, 0u, 1u, 0u);
        TTI_STALLWAIT(STALL_PACK, WAIT_FPU);
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        wait_tensix(WAIT_PACK);
        FENCE();
        const auto *lp = (const float *)out_l1;
        if (dump_logits && gd.logits_dram_addr != 0u) {
            noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[s & 7u], gd.logits_dram_addr + (s >> 3) * 64u, out_l1, 64u,
                               ID_OUT_WR, true, w & 3u);
            noc_wait_id(NOC1_BASE, ID_OUT_WR);
        }
        for (uint32_t l = 0u; l < 16u; ++l) {
            const uint32_t vid = vocab_base + s * 16u + l;
            if (vid < TT_Q38_VOCAB && (lp[l] > best_v || (lp[l] == best_v && vid < best_id))) {
                best_v = lp[l];
                best_id = vid;
            }
        }
    }
    // Gather local argmaxes on Root -> 4-chip argmax via `DRAM8-AG` (64 B/ch)!
    auto *my_a = (uint32_t *)out_l1;
    my_a[0] = q38_f32_to_u32(best_v);
    my_a[1] = best_id;
    my_a[2] = 0u;
    my_a[3] = 0u;
    FENCE_L1();
    if (g_cfg.is_root) {
        auto *dp = (uint32_t *)(arg_l1 + w * 16u);
        dp[0] = my_a[0];
        dp[1] = my_a[1];
    } else {
        noc_write_async_on(NOC0_BASE, g_cfg.root_noc0, arg_l1 + w * 16u, out_l1, 16u, ID_UNI, true, 0u);
    }
    pf_sync_chip();

    int32_t top1 = 0;
    if (g_cfg.is_root) {
        float cb_v = -1e30f;
        uint32_t cb_id = 0u;
        for (uint32_t wi = 0u; wi < nw; ++wi) {
            const auto *sp = (const uint32_t *)(arg_l1 + wi * 16u);
            const float v = q38_u32_to_f32(sp[0]);
            const uint32_t id = sp[1];
            if (v > cb_v || (v == cb_v && id < cb_id)) {
                cb_v = v;
                cb_id = id;
            }
        }
        auto *cp = (uint32_t *)out_l1;
        for (uint32_t u = 0u; u < 16u; ++u)
            cp[u] = 0u;
        cp[0] = q38_f32_to_u32(cb_v);
        cp[1] = cb_id;
        FENCE_L1();
        if (nc > 1u) {
            noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[0], sc.aux_work_addr + g_cfg.chip_idx * 64u, out_l1, 64u,
                               ID_OUT_WR, true, 0u);
            noc_wait_id(NOC1_BASE, ID_OUT_WR);
        }
        top1 = int32_t(cb_id);
    }
    pf_sync_chip();
    if (nc > 1u) {
        pf_eth_dram8_sync(sc.aux_work_addr + g_cfg.chip_idx * 64u, sc.aux_work_addr, 64u, false);
        if (g_cfg.is_root) {
            noc_read_sync(g_cfg.dram_noc0[0], sc.aux_work_addr, arg_l1, 256u);
            float gb_v = -1e30f;
            uint32_t gb_id = 0u;
            for (uint32_t c = 0u; c < nc; ++c) {
                const auto *sp = (const uint32_t *)(arg_l1 + c * 64u);
                const float v = q38_u32_to_f32(sp[0]);
                const uint32_t id = sp[1];
                if (v > gb_v || (v == gb_v && id < gb_id)) {
                    gb_v = v;
                    gb_id = id;
                }
            }
            top1 = int32_t(gb_id);
        }
    }
    return top1;
}

// MTP 4-Stream Input Fusion (`H_res[0..valid_len-2]` + `emb[1..valid_len-1]` -> `H_res_mtp` in `sc.hres_addr`!)
// Exact match to `qwen38::mtp_input_fusion_ref` (global 10240-wide RMSNorm on H_res, 2560-wide RMSNorm on emb!).
[[gnu::noinline, gnu::optimize("Os")]] static void pf_run_mtp_input_fusion(const PfGlobalDesc &gd, const PfScratchDesc &sc, uint32_t seq_len,
                                                      uint32_t valid_len, bool has_next = false) {
    const uint32_t n_mtp = has_next ? valid_len : ((valid_len >= 2u) ? (valid_len - 1u) : 0u);
    if (n_mtp == 0u)
        return;
    const uint32_t nc = g_cfg.num_chips, w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t t_loc = seq_len / nc, sm = t_loc >> 6, t_base = g_cfg.chip_idx * t_loc;

    // Broadcast tokens (incl. optional `toks[valid_len]`!) + pre_fc_norm_emb (5 KB) + pre_fc_norm_hid[0..3] (20 KB)!
    const uint32_t tok_l1 = TT_PF_L1_ARENA_ADDR;             // up to 16448 B (<= 4112 tokens)
    const uint32_t ne_l1 = TT_PF_L1_ARENA_ADDR + 0x04100u;   // 5120 B
    const uint32_t nh_l1 = TT_PF_L1_ARENA_ADDR + 0x06000u;   // 4 x 5120 B = 20 KB
    const uint32_t tok_bytes = ((seq_len + 16u) * 4u + 63u) & ~63u;
    if (g_cfg.is_root) {
        noc_read_sync(g_cfg.dram_noc0[0], sc.tokens_dram_addr, tok_l1, tok_bytes);
        noc_read_sync(g_cfg.dram_noc0[0], gd.mtp_pre_norm_emb, ne_l1, 5120u);
        for (uint32_t s = 0u; s < 4u; ++s)
            noc_read_sync(g_cfg.dram_noc0[s], gd.mtp_pre_norm_hid, nh_l1 + s * 5120u, 5120u);
        mcast_all(tok_l1, tok_l1, tok_bytes);
        mcast_all(ne_l1, ne_l1, 0x06F00u);
    }
    pf_sync_chip();

    // 1. 32-Lane SFPU parallel global-10240 RMSNorm(H_res[t]) & 2560 RMSNorm(emb[t+1]) (`q8` = 8 rows/task -> ~1 task/core!)
    const uint32_t nhw4_l1 = TT_PF_L1_ARENA_ADDR + 0x0C000u; // 4 x 160 x 128 B = 80 KB: 4-row-dup pre_fc_norm_hid
    const uint32_t e_l1 = TT_PF_L1_ARENA_ADDR + 0x20000u;    // 8 x 5120 B = 40 KB BF16 embeddings
    const uint32_t f_tr = TT_PF_L1_ARENA_ADDR + 0x2A000u;    // 160 x 256 B = 40 KB HW-transposed emb faces
    const uint32_t hr_l1 = TT_PF_L1_ARENA_ADDR + 0x34000u;   // 4 x 160 x 256 B = 160 KB face-tiled H_res[0..3]
    const uint32_t out_l1 = TT_PF_L1_ARENA_ADDR + 0x5C000u;  // 8 x 256 B = 2 KB normalized face pack staging
    const uint32_t tmp_sc = TT_PF_L1_ARENA_ADDR + 0x5D000u;  // 512 B FP32 sumsq / ir_f32 staging
    const auto *toks = (const uint32_t *)tok_l1;
    const uint32_t ch_slots = (sm + 7u) >> 3;
    const uint32_t s_stride = ch_slots * 40u * TT_MM_BF16_BLOCK_BYTES;
    const uint32_t n_tasks = sm * 8u;

    // Prebuild 4-row-dup `pre_fc_norm_hid` once per core (only if this core has >= 1 valid task!).
    bool built_nhw4 = false;
    for (uint32_t task = w; task < n_tasks; task += nw) {
        const uint32_t lgm = task >> 3, r0 = (task & 7u) << 3, tl0 = (lgm << 6) + r0, lch = lgm & 7u;
        const uint32_t gm_40 = (lgm >> 3) * (40u * TT_MM_BF16_BLOCK_BYTES);
        const uint32_t tg0 = t_base + tl0;
        const uint32_t nv = (tg0 < n_mtp) ? ((n_mtp - tg0 < 8u) ? (n_mtp - tg0) : 8u) : 0u;
        if (nv == 0u) {
            auto *zp = (uint32_t *)out_l1;
            for (uint32_t u = 0u; u < 64u; ++u) zp[u] = 0u;
            FENCE_L1();
            uint32_t infl = 0u;
            for (uint32_t f = 0u; f < 160u; ++f) {
                const uint32_t gn = f >> 2, fc = f & 3u;
                const uint32_t foff = gm_40 + gn * 8192u + (fc * 64u + r0) * 32u;
                noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[lch], sc.x_act_addr + foff, out_l1, 256u, ID_OUT_WR, true, w & 3u);
                if (++infl == 8u) { noc_wait_id(NOC1_BASE, ID_OUT_WR); infl = 0u; }
                for (uint32_t s = 0u; s < 4u; ++s) {
                    noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[lch], sc.norm_res_addr + s * s_stride + foff, out_l1,
                                       256u, ID_OUT_WR, true, (w + s) & 3u);
                    if (++infl == 8u) { noc_wait_id(NOC1_BASE, ID_OUT_WR); infl = 0u; }
                }
            }
            noc_wait_id(NOC1_BASE, ID_OUT_WR);
            continue;
        }
        if (!built_nhw4) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                const auto *nhw = (const uint32_t *)(nh_l1 + s * 5120u);
                for (uint32_t f = 0u; f < 160u; ++f) {
                    const uint32_t *sp = nhw + f * 8u;
                    auto *dp = (uint32_t *)(nhw4_l1 + (s * 160u + f) * 128u);
                    for (uint32_t r4 = 0u; r4 < 4u; ++r4)
                        for (uint32_t u = 0u; u < 8u; ++u) dp[r4 * 8u + u] = sp[u];
                }
            }
            FENCE_L1();
            built_nhw4 = true;
        }
        // 1a. Async read `nv` embeddings + 32-lane SFPU RMSNorm(2560) + HW transpose -> `sc.x_act_addr`!
        for (uint32_t r = 0u; r < nv; ++r) {
            const uint32_t tg = tg0 + r;
            const uint32_t su = g_pack.active ? (tg / g_pack.seg_len) : 0u;
            const uint32_t lt = g_pack.active ? (tg - su * g_pack.seg_len) : tg;
            const uint32_t tid = (g_pack.active && (lt + 1u == g_pack.seg_len)) ? g_pack.next_tok[su] : toks[tg + 1u];
            noc_read_async(g_cfg.dram_noc0[tid & 7u], gd.embed_dram_addr + (tid >> 3) * 5120u, e_l1 + r * 5120u, 5120u,
                           ID_AUX0, r & 3u);
        }
        for (uint32_t r = nv; r < 8u; ++r) {
            auto *zp = (uint32_t *)(e_l1 + r * 5120u);
            for (uint32_t u = 0u; u < 1280u; ++u) zp[u] = 0u;
        }
        noc_wait_id(NOC0_BASE, ID_AUX0);
        FENCE_L1();
        pf_vec_setup(false);
        for (uint32_t r = 0u; r < nv; ++r) {
            const uint32_t er = e_l1 + r * 5120u;
            if (r > 0u) pf_vec_set_pack_fmt(false);
            const float sq = pf_ple_sumsq_bf16_2560(er, tmp_sc);
            pf_vec_set_pack_fmt(true);
            pf_vec_load_imm(5u, q38_rsqrtf(sq * (1.0f / float(TT_Q38_DIM)) + 1e-6f));
            for (uint32_t b0 = 0u; b0 < 40u; b0 += 16u) {
                const uint32_t nb = (40u - b0 < 16u) ? (40u - b0) : 16u;
                pf_vec_unpack_bf16(er + b0 * 128u, nb * 4u, 0u, (b0 > 0u) ? WAIT_PACK : 0u);
                pf_vec_unpack_bf16_fast(ne_l1 + b0 * 128u, nb * 4u, 64u);
                for (uint32_t b = 0u; b < nb; ++b)
                    for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                        const uint32_t dr = b * 4u + eo;
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + dr));
                        TTI_SFPADD(10u, 1u, 10u, 1u, 0u);
                        TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                        TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
                    }
                pf_vec_pack(0u, nb, er + b0 * 128u);
            }
            wait_tensix(WAIT_PACK);
        }
        FENCE();
        pf_hw_tr_setup(false);
        for (uint32_t kg = 0u; kg < 20u; ++kg)
            pf_hw_tr_block8(e_l1 + kg * 256u, 5120u, f_tr + kg * 8u * 256u, 256u, 8u, 8u);
        wait_tensix(WAIT_PACK);
        FENCE();
        uint32_t infl = 0u;
        for (uint32_t f = 0u; f < 160u; ++f) {
            const uint32_t gn = f >> 2, fc = f & 3u;
            noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[lch], sc.x_act_addr + gm_40 + gn * 8192u + (fc * 64u + r0) * 32u,
                               f_tr + f * 256u, 256u, ID_OUT_WR, true, w & 3u);
            if (++infl == 8u) { noc_wait_id(NOC1_BASE, ID_OUT_WR); infl = 0u; }
        }
        // 1b. Async read face-tiled `H_res[0..3]` (640 x 256 B) + ZERO-TRANSPOSE 32-lane SFPU 10240-wide RMSNorm!
        uint32_t r_infl = 0u;
        for (uint32_t s = 0u; s < 4u; ++s) {
            for (uint32_t f = 0u; f < 160u; ++f) {
                const uint32_t gn = f >> 2, fc = f & 3u;
                noc_read_async(g_cfg.dram_noc0[lch], sc.hres_addr + pf_hres_blk_off(s, lgm, gn) + fc * 2048u + r0 * 32u,
                               hr_l1 + (s * 160u + f) * 256u, 256u, ID_AUX0, (w + f) & 3u);
                if (++r_infl == 8u) { noc_wait_id(NOC0_BASE, ID_AUX0); r_infl = 0u; }
            }
        }
        noc_wait_id(NOC0_BASE, ID_AUX0);
        noc_wait_id(NOC1_BASE, ID_OUT_WR);
        FENCE();
        pf_vec_setup(false);
        TTI_SFPLOADI(4u, 0u, 0u);
        TTI_SFPLOADI(5u, 0u, 0u);
        for (uint32_t fi = 0u; fi < 640u; fi += 8u) {
            if (fi == 0u) pf_vec_unpack_bf16(hr_l1, 64u, 0u);
            else pf_vec_unpack_bf16_fast(hr_l1 + fi * 256u, 64u, 0u);
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t b = j * 8u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, b + 0u)); TTI_SFPMAD(0u, 0u, 4u, 4u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, b + 2u)); TTI_SFPMAD(0u, 0u, 4u, 4u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, b + 4u)); TTI_SFPMAD(0u, 0u, 5u, 5u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, b + 6u)); TTI_SFPMAD(0u, 0u, 5u, 5u, 0u);
            }
        }
        TTI_SFPSTORE(4u, 3u, 0u, 0u);
        TTI_SFPSTORE(5u, 3u, 0u, 4u);
        pf_vec_pack(0u, 2u, tmp_sc);
        wait_tensix(WAIT_PACK);
        FENCE();
        auto *tf = (float *)tmp_sc;
        float ir_v[8];
        for (uint32_t r = 0u; r < 8u; ++r) {
            float sq = 0.0f;
            if (r < nv) {
                for (uint32_t c = 0u; c < 16u; c += 2u) sq += tf[r * 16u + c];
                ir_v[r] = q38_rsqrtf(sq * (1.0f / 10240.0f) + 1e-6f);
            } else {
                ir_v[r] = 0.0f;
            }
        }
        for (uint32_t r = 0u; r < 8u; ++r)
            for (uint32_t c = 0u; c < 16u; ++c) tf[r * 16u + c] = ir_v[r];
        FENCE_L1();
        pf_vec_restore_f32_unpack();
        pf_vec_unpack_f32(tmp_sc, 2u, 128u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        TTI_SFPLOAD(4u, 3u, 0u, 128u);
        TTI_SFPLOAD(5u, 3u, 0u, 132u);
        pf_vec_set_pack_fmt(true);
        bool armed = false;
        for (uint32_t s = 0u; s < 4u; ++s) {
            for (uint32_t f0 = 0u; f0 < 160u; f0 += 8u) {
                const uint32_t h_src = hr_l1 + (s * 160u + f0) * 256u;
                const uint32_t w_src = nhw4_l1 + (s * 160u + f0) * 128u;
                if (!armed) { pf_vec_unpack_bf16(h_src, 64u, 0u); armed = true; }
                else pf_vec_unpack_bf16_fast(h_src, 64u, 0u, WAIT_PACK);
                pf_vec_unpack_bf16_fast(w_src, 32u, 64u);
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t b = j * 8u, wb = 64u + j * 4u;
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, wb + 0u)); TTI_SFPADD(10u, 1u, 10u, 1u, 0u);
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, wb + 2u)); TTI_SFPADD(10u, 2u, 10u, 2u, 0u);
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, b + 0u)); TTI_SFPMUL(0u, 4u, 9u, 0u, 0u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, b + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, b + 2u)); TTI_SFPMUL(0u, 4u, 9u, 0u, 0u); TTI_SFPMUL(0u, 2u, 9u, 0u, 0u); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, b + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, b + 4u)); TTI_SFPMUL(0u, 5u, 9u, 0u, 0u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, b + 4u));
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, b + 6u)); TTI_SFPMUL(0u, 5u, 9u, 0u, 0u); TTI_SFPMUL(0u, 2u, 9u, 0u, 0u); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, b + 6u));
                }
                noc_wait_id(NOC1_BASE, ID_OUT_WR);
                pf_vec_pack(0u, 16u, out_l1);
                wait_tensix(WAIT_PACK);
                FENCE();
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t f = f0 + j, gn = f >> 2, fc = f & 3u;
                    noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[lch],
                                       sc.norm_res_addr + s * s_stride + gm_40 + gn * 8192u + (fc * 64u + r0) * 32u,
                                       out_l1 + j * 256u, 256u, ID_OUT_WR, true, (w + j) & 3u);
                }
            }
        }
        noc_wait_id(NOC1_BASE, ID_OUT_WR);
    }
    pf_sync_chip();

    // 2. `trisc_mm` `fc_emb` ([T_loc, 2560] -> `gr_ctrl_addr`) + 4x `fc_hid` ([T_loc, 2560] -> `gr_up_addr + s*s_stride`)!
    pf_run_trisc_mm(sm, TT_Q38_DIM / 16u, 40u, 16u, TT_MM_FMT_BFP8, 1u, sc.x_act_addr, gd.mtp_fc_emb_mm, sc.gr_ctrl_addr,
                    1u, true, g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;
    for (uint32_t s = 0u; s < 4u; ++s) {
        pf_run_trisc_mm(sm, TT_Q38_DIM / 16u, 40u, 16u, TT_MM_FMT_BFP8, 1u, sc.norm_res_addr + s * s_stride,
                        gd.mtp_fc_hid_mm, sc.gr_up_addr + s * s_stride, 1u, true, g_brisc_tensix_dirty);
        g_brisc_tensix_dirty = false;
    }

    // 3. Fuse `H_res_mtp[s][t] = fc_hid[s][t] + fc_emb[t]` directly into face-tiled BF16 `sc.hres_addr` (32-lane SFPU)!
    const uint32_t eb_l1 = TT_PF_L1_ARENA_ADDR;              // 8192 B fc_emb N-block
    const uint32_t hb_l1 = TT_PF_L1_ARENA_ADDR + 0x02000u;   // 8192 B fc_hid N-block
    const uint32_t ho_l1 = TT_PF_L1_ARENA_ADDR + 0x04000u;   // 8192 B BF16 H_res N-block
    pf_vec_setup(true);
    bool bf_ok = false;
    for (uint32_t task = w; task < sm * 40u; task += nw) {
        const uint32_t lgm = task / 40u, gn = task - lgm * 40u, lch = lgm & 7u;
        const uint32_t gm_40 = (lgm >> 3) * (40u * TT_MM_BF16_BLOCK_BYTES);
        const uint32_t tg0 = t_base + (lgm << 6);
        noc_read_chunked(g_cfg.dram_noc0[lch], sc.gr_ctrl_addr + gm_40 + gn * 8192u, eb_l1, 8192u, ID_AUX0, w & 3u);
        noc_wait_id(NOC0_BASE, ID_AUX0);
        for (uint32_t s = 0u; s < 4u; ++s) {
            noc_read_chunked(g_cfg.dram_noc0[lch], sc.gr_up_addr + s * s_stride + gm_40 + gn * 8192u, hb_l1, 8192u,
                             ID_AUX0, (w + s) & 3u);
            noc_wait_id(NOC0_BASE, ID_AUX0);
            for (uint32_t fc = 0u; fc < 4u; ++fc) {
                if (!bf_ok) {
                    pf_vec_unpack_bf16(eb_l1 + fc * 2048u, 64u, 0u);
                    bf_ok = true;
                } else {
                    pf_vec_unpack_bf16_fast(eb_l1 + fc * 2048u, 64u, 0u);
                }
                pf_vec_unpack_bf16_fast(hb_l1 + fc * 2048u, 64u, 64u);
                for (uint32_t b = 0u; b < 16u; ++b)
                    for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                        const uint32_t dr = b * 4u + eo;
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + dr));
                        TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
                    }
                pf_vec_pack(0u, 16u, ho_l1 + fc * 2048u);
                wait_tensix(WAIT_PACK);
            }
            FENCE();
            if (tg0 + 64u > n_mtp) {
                const uint32_t vr = (tg0 < n_mtp) ? (n_mtp - tg0) : 0u;
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    auto *zp = (uint32_t *)(ho_l1 + fc * 2048u + vr * 32u);
                    for (uint32_t u = 0u; u < (64u - vr) * 8u; ++u) zp[u] = 0u;
                }
                FENCE_L1();
            }
            noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[lch], sc.hres_addr + pf_hres_blk_off(s, lgm, gn), ho_l1,
                                 8192u, ID_OUT_WR, (w + s) & 3u);
            noc_wait_id(NOC1_BASE, ID_OUT_WR);
        }
    }
    pf_sync_chip();
}

} // namespace q38pf
