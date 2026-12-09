// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dedicated B=1 Gated Residual (GR) kernel for `brisc_qwen38_decode.cpp`:
// - Leads 0..3 own replicated streams 0..3 permanently in FP32 and fuse GR Write + Next GR RMSNorm!
// - Helpers run 5 K-part down+inject (K=2048 BFP8-LoFi) and 40-block/chip up+mix (K=320 BFP8-LoFi + SFPU sigmoid)
//   with ONLY 2 PCIe P2P rounds per GR (192 B/ch + 1280 B/ch) and async next-phase weight prefetch!
#pragma once

#include "qwen38_dec_sfpu.h"

namespace q38dec {

// Initialize all 4 replicated residual streams H_res[0..3] from a 2560 BF16 vector at `src_bf16`
// (already multicast to all leads).
static inline void gr_init_hres_from_bf16(uint32_t src_bf16) {
    if (!g_cfg.is_lead) {
        return;
    }
    const auto *src = (const uint16_t *)src_bf16;
    if (g_cfg.num_leads >= 8u) {
        const uint32_t half = g_cfg.core_idx >> 2;
        auto *dst = (float *)TT_DEC_L1_LEAD_HRES_ADDR;
        const uint16_t *sp = src + half * (TT_Q38_DIM / 2u);
        for (uint32_t i = 0u; i < TT_Q38_DIM / 2u; ++i) {
            dst[i] = q38_bf16_to_f32(sp[i]);
        }
    } else if (g_cfg.num_leads >= 4u) {
        if (g_cfg.core_idx < 4u) {
            auto *dst = (float *)TT_DEC_L1_LEAD_HRES_ADDR;
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                dst[i] = q38_bf16_to_f32(src[i]);
            }
        }
    } else if (g_cfg.core_idx == 0u) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            auto *dst = (float *)(TT_DEC_L1_LEAD_HRES_ADDR + s * TT_Q38_DIM * 4u);
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                dst[i] = q38_bf16_to_f32(src[i]);
            }
        }
    }
}

// Fused 4-strip K=320 BFP8-LoFi GR up_proj + SFPU 4-stream sigmoid mix -> 16 BF16 directly in Dst!
// Eliminates 4x L1 pack/unpack bounce, scalar 4-stream sum, and scalar FP32->BF16 conversion!
static inline void gr_up_proj_and_mix_16(uint32_t stage_up, uint32_t norm4_l1, uint32_t out_bf16) {
    mvmul_setup_row1(TT_Q38_WFMT_BFP8, 20u, TT_DEC_L1_GR_CTRL_ADDR, false);
    TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);
    for (uint32_t st_i = 0u; st_i < 4u; ++st_i) {
        if (st_i > 0u) {
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
        }
        cfg(65u, (20u << 16) | 16u);
        set_base_cfg(L1Base::Unpack0, stage_up + st_i * 5440u);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
        FENCE();
        TTI_DMANOP;
        TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
        const uint32_t d0 = st_i * 16u;
        const uint32_t d8 = d0 + 8u;
        for (uint32_t g = 0u; g < 5u; ++g) {
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            tensix_instruction(TT_OP_MVMUL(0u, 1u, 2u, d0));
            tensix_instruction(TT_OP_MVMUL(0u, 1u, 2u, d8));
            tensix_instruction(TT_OP_MVMUL(0u, 1u, 2u, d0));
            if (g_dec_hifi2) {
                tensix_instruction(TT_OP_MVMUL(0u, 1u, 4u, d8));
                tensix_instruction(TT_OP_MVMUL(0u, 1u, 2u, d0));
                tensix_instruction(TT_OP_MVMUL(0u, 1u, 2u, d8));
                tensix_instruction(TT_OP_MVMUL(0u, 1u, 2u, d0));
            }
            tensix_instruction(TT_OP_MVMUL(3u, 1u, 7u, d8));
        }
    }
    // Fold Dst[st_i*16] += Dst[st_i*16 + 8] for all 4 streams!
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    for (uint32_t st_i = 0u; st_i < 4u; ++st_i) {
        const uint32_t d0 = st_i * 16u;
        const uint32_t d8 = d0 + 8u;
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d0));
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d0 + 2u));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, d8));
        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, d8 + 2u));
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d0));
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, d0 + 2u));
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU | WAIT_SFPU);
    // Unpack 4 x 16 = 64 BF16 norm values into Dst[64..67], compute 0.25*sigmoid(g)*norm, sum 4 streams via SFPTRANSP!
    invalidate_mvmul_cfg();
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (bf16 << 25) | (1u << 29));
    sfpu_unpack_bf16_to_dst(norm4_l1, 64u, 64u);
    for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 0u + eo));
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 16u + eo));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 32u + eo));
        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 48u + eo));
        TTI_SFPTRANSP(0u, 0u, 0u, 0u); // L0 rows 0..3 = streams 0..3!
        sfpu_sigmoid_lreg0();
        TTI_SFPMULI(0x3E80u, 0u, 0u); // * 0.25f
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + eo));
        TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
        TTI_SFPTRANSP(0u, 0u, 0u, 0u); // L0..L3 row 0 = streams 0..3!
        TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
        TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 0u + eo));
    }
    set_base_cfg(L1Base::Pack, out_bf16);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
    TTI_SETADC(4u, 0u, 1u, 0u);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u); // pack 1 row (16 BF16 = 32 B)
    wait_tensix(WAIT_PACK);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

static inline void gr_prefetch_down(const DecGrDesc &gr) {
    if (g_cfg.is_lead) {
        return;
    }
    const uint32_t total_s = gr.down_strips;
    const uint32_t first_s = (total_s * g_cfg.chip_idx) / g_cfg.num_chips;
    const uint32_t end_s = (total_s * (g_cfg.chip_idx + 1u)) / g_cfg.num_chips;
    const uint32_t total_parts = (end_s - first_s) * 5u;
    const uint32_t h = g_cfg.helper_idx;
    if (h < total_parts) {
        constexpr uint32_t kPartBytes = 2048u * 17u;
        noc_read_async(g_cfg.dram_coord[h & 7u], gr.down_dram_addr + (h >> 3) * kPartBytes, TT_DEC_L1_W_STAGE_ADDR,
                       kPartBytes, 0u);
    }
}

// Run one complete Gated Residual step:
// - If `do_write`: fuses GR Write (`H_res[s] += 2*sigmoid(0.25*prev_inj[s]) * X_ACT`) before RMSNorm!
// - Computes `down_proj + inject` (5 K-parts) -> PCIe Round 1 (`TT_DEC_L1_GR_CTRL_ADDR`)
// - Computes `up_proj + mix` (40 blocks/chip) -> PCIe Round 2 (`TT_DEC_L1_X_ACT_ADDR`)
// - Optional prefetch callback fires next phase's DRAM read BEFORE waiting on Round 2 release!
template<typename PrefetchNext>
[[gnu::noinline]] static void run_gr_step(const DecGrDesc &gr, bool do_write, const float prev_inj[4],
                                          const PrefetchNext &prefetch_next, uint32_t gr_cache_idx = 0xFFFFFFFFu,
                                          bool down_prefetched = false) {
    const uint32_t r_norm = ++g_round;
    const uint32_t r_ctrl = ++g_round;
    const uint32_t r_mix = ++g_round;

    const uint32_t total_s = gr.down_strips;
    const uint32_t first_s = (total_s * g_cfg.chip_idx) / g_cfg.num_chips;
    const uint32_t end_s = (total_s * (g_cfg.chip_idx + 1u)) / g_cfg.num_chips;
    const uint32_t s_cnt = end_s - first_s;
    const uint32_t total_parts = s_cnt * 5u;
    const uint32_t blocks = 160u / g_cfg.num_chips;
    const uint32_t blk0 = g_cfg.chip_idx * blocks;
    constexpr uint32_t kPartBytes = 2048u * 17u;      // 34,816 B (64B aligned)
    constexpr uint32_t kUpBlkBytes = 4u * 320u * 17u; // 21,760 B (64B aligned)

    if (g_cfg.is_lead) {
        if (g_cfg.num_leads >= 8u) {
            // 8-Lead half-split: Leads 0..3 own low 1280, Leads 4..7 own high 1280; hc_norm L1-cached (0 DRAM reads)!
            const uint32_t s = g_cfg.core_idx & 3u;
            const uint32_t half = g_cfg.core_idx >> 2;
            const uint32_t hres = TT_DEC_L1_LEAD_HRES_ADDR;
            const bool cached_nw = (gr_cache_idx < 97u);
            const uint32_t nw_l1 =
                cached_nw ? (TT_DEC_L1_GDN_CONV_ADDR + gr_cache_idx * 2560u) : (TT_DEC_L1_LEAD_HRES_ADDR + 0x4000u);
            const uint32_t norm_out = TT_DEC_L1_LEAD_HRES_ADDR + 0x8000u;
            const uint32_t tmp_sc = TT_DEC_L1_LEAD_HRES_ADDR + 0xA000u;
            if (!cached_nw) {
                noc_read_async(g_cfg.dram_coord[s], gr.hc_norm_addr + half * 2560u, nw_l1, 2560u, 0u);
            }
            const float cf = do_write ? (2.0f * q38_sigmoid(0.25f * prev_inj[s])) : 0.0f;
            // Peer handoff slots live at tmp_sc + 256 / + 320 (strictly outside sfpu_pack_blocks's 256 B [tmp_sc, +256))!
            const float sum_half =
                sfpu_gr_write_half_sumsq(hres, TT_DEC_L1_X_ACT_ADDR + half * 2560u, cf, do_write, tmp_sc);
            float inv_rms = 0.0f;
            if (half == 1u) {
                post_sequenced(g_cfg.lead_coords[s], tmp_sc + 256u, tmp_sc, 4u, TT_DEC_L1_HANDOFF_ADDR + s * 16u,
                               r_norm);
                // Overlap first 16 blocks of L1-cached nw_bf16 unpack with 4B inv_rms round-trip!
                if (cached_nw) {
                    sfpu_unpack_bf16_to_dst(nw_l1, 16u * 64u, 80u);
                }
                wait_exact(TT_DEC_L1_HANDOFF_ADDR + (4u + s) * 16u, r_norm);
                inv_rms = *(const float *)(tmp_sc + 256u);
            } else {
                if (cached_nw) {
                    sfpu_unpack_bf16_to_dst(nw_l1, 16u * 64u, 80u);
                }
                wait_exact(TT_DEC_L1_HANDOFF_ADDR + s * 16u, r_norm);
                const float tot_sq = sum_half + *(const float *)(tmp_sc + 256u);
                inv_rms = q38_rsqrtf(tot_sq * (1.0f / float(TT_Q38_DIM)) + kRmsEps);
                *(float *)(tmp_sc + 320u) = inv_rms;
                post_sequenced(g_cfg.lead_coords[s + 4u], tmp_sc + 256u, tmp_sc + 320u, 4u,
                               TT_DEC_L1_HANDOFF_ADDR + (4u + s) * 16u, r_norm);
            }
            if (!cached_nw) {
                noc_wait_id(NOC0_BASE, 0u);
                FENCE();
            }
            sfpu_gr_norm_half_finish(nw_l1, norm_out, inv_rms, cached_nw);
            const uint32_t slot = s * 2u + half;
            if (slot == 0u) {
                mcast_all_src_dst(norm_out, TT_DEC_L1_GR_NORM_ADDR, 2560u);
            } else {
                round_contribute(norm_out, TT_DEC_L1_GR_NORM_ADDR + slot * 2560u, 2560u, slot, r_norm);
            }
            if (g_cfg.core_idx == 0u) {
                wait_exact(TT_DEC_L1_ROUND_SEQ_ADDR + 1u * 16u, r_norm);
                mcast_all_src_dst(TT_DEC_L1_GR_NORM_ADDR + 2560u, TT_DEC_L1_GR_NORM_ADDR + 2560u, 2560u);
                for (uint32_t st = 1u; st < 4u; ++st) {
                    wait_exact(TT_DEC_L1_ROUND_SEQ_ADDR + (st * 2u) * 16u, r_norm);
                    wait_exact(TT_DEC_L1_ROUND_SEQ_ADDR + (st * 2u + 1u) * 16u, r_norm);
                    mcast_all_src_dst(TT_DEC_L1_GR_NORM_ADDR + st * 5120u, TT_DEC_L1_GR_NORM_ADDR + st * 5120u, 5120u);
                }
                round_release(r_norm);
            }
        } else if (g_cfg.num_leads >= 4u) {
            if (g_cfg.core_idx < 4u) {
                const uint32_t s = g_cfg.core_idx;
                const uint32_t hres = TT_DEC_L1_LEAD_HRES_ADDR;
                const uint32_t nw_l1 = TT_DEC_L1_LEAD_HRES_ADDR + 0x4000u;
                const uint32_t norm_out = TT_DEC_L1_LEAD_HRES_ADDR + 0x8000u;
                const uint32_t tmp_sc = TT_DEC_L1_LEAD_HRES_ADDR + 0xA000u;
                noc_read_async(g_cfg.dram_coord[s], gr.hc_norm_addr, nw_l1, TT_Q38_DIM * 2u, 0u);
                const float cf = do_write ? (2.0f * q38_sigmoid(0.25f * prev_inj[s])) : 0.0f;
                sfpu_gr_write_and_norm_2560(hres, TT_DEC_L1_X_ACT_ADDR, nw_l1, norm_out, cf, do_write, tmp_sc, 0u);
                if (s == 0u) {
                    mcast_all_src_dst(norm_out, TT_DEC_L1_GR_NORM_ADDR, 5120u);
                } else {
                    round_contribute(norm_out, TT_DEC_L1_GR_NORM_ADDR + s * 5120u, 5120u, s, r_norm);
                }
            }
            if (g_cfg.core_idx == 0u) {
                for (uint32_t s = 1u; s < 4u; ++s) {
                    wait_exact(TT_DEC_L1_ROUND_SEQ_ADDR + s * 16u, r_norm);
                    mcast_all_src_dst(TT_DEC_L1_GR_NORM_ADDR + s * 5120u, TT_DEC_L1_GR_NORM_ADDR + s * 5120u, 5120u);
                }
                round_release(r_norm);
            }
        } else if (g_cfg.core_idx == 0u) {
            // Single-lead fallback (8-core ttsim): Root runs all 4 streams sequentially.
            const uint32_t nw_l1 = TT_DEC_L1_SCRATCH_ADDR;
            const uint32_t tmp_sc = TT_DEC_L1_SCRATCH_ADDR + 0x4000u;
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t hres = TT_DEC_L1_LEAD_HRES_ADDR + s * TT_Q38_DIM * 4u;
                noc_read_async(g_cfg.dram_coord[s], gr.hc_norm_addr, nw_l1, TT_Q38_DIM * 2u, 0u);
                const float cf = do_write ? (2.0f * q38_sigmoid(0.25f * prev_inj[s])) : 0.0f;
                sfpu_gr_write_and_norm_2560(hres, TT_DEC_L1_X_ACT_ADDR, nw_l1, TT_DEC_L1_GR_NORM_ADDR + s * 5120u, cf,
                                            do_write, tmp_sc, 0u);
                mcast_all_src_dst(TT_DEC_L1_GR_NORM_ADDR + s * 5120u, TT_DEC_L1_GR_NORM_ADDR + s * 5120u, 5120u);
            }
            round_release(r_norm);
        }

        if (g_cfg.core_idx == 0u) {
            // Global Round 1: GR controls (32 B/strip: 20 BF16 control strips + 1 FP32 inject[4] strip).
            uint32_t c_bytes[TT_DEC_MAX_CHIPS];
            for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
                const uint32_t c0 = (total_s * c) / g_cfg.num_chips;
                const uint32_t c1 = (total_s * (c + 1u)) / g_cfg.num_chips;
                c_bytes[c] = (c1 - c0) * 32u;
            }
            round_collect(s_cnt, r_ctrl);
            round_exchange(TT_DEC_L1_GR_CTRL_ADDR, c_bytes, r_ctrl);
            round_release(r_ctrl);

            // Global Round 2: GR mix -> X_ACT (40 x 32 B = 1280 B/chip -> 5120 B BF16).
            round_gather_equal(blocks, TT_DEC_L1_X_ACT_ADDR, blocks * 32u, r_mix);
            wait_round(r_mix);
        } else {
            wait_round(r_mix);
        }
        return;
    }

    // Helpers:
    // On silicon (nh>=72, blocks==40): up_proj runs on DISJOINT helpers 32..71 (b = h-32, ch = b&7 == h&7)!
    // -> All 40 up_proj helpers prefetch at t=0 (100% in L1 before r_ctrl!) AND pre-gather norm4 during down_proj,
    // -> Helpers 0..31 & 72..111 (72 helpers!) start prefetch_next() IMMEDIATELY after r_ctrl (+2.5 us FREE DRAM)!
    const uint32_t h = g_cfg.helper_idx;
    const uint32_t nh = g_cfg.num_helpers;
    const bool disjoint_up = (nh >= 72u && blocks == 40u && total_parts <= 32u);
    bool prefetched_down = false;
    bool prefetched_up = false;
    if (h < total_parts) {
        if (!down_prefetched) {
            noc_read_async(g_cfg.dram_coord[h & 7u], gr.down_dram_addr + (h >> 3) * kPartBytes, TT_DEC_L1_W_STAGE_ADDR,
                           kPartBytes, 0u);
        }
        prefetched_down = true;
    } else if (!disjoint_up && h < blocks) {
        noc_read_async(g_cfg.dram_coord[h & 7u], gr.up_dram_addr + (h >> 3) * kUpBlkBytes, TT_DEC_L1_W_STAGE_ADDR,
                       kUpBlkBytes, 0u);
        prefetched_up = true;
    }

    wait_round(r_norm);

    // Fire up_proj prefetch on disjoint helpers 32..71 AFTER r_norm (when down_proj DRAM is done -> ZERO contention!)
    // and pre-gather 128 B norm4 while down_proj + r_ctrl runs (100% hidden before r_ctrl returns)!
    if (disjoint_up && h >= 32u && h < 72u) {
        const uint32_t b = h - 32u;
        noc_read_async(g_cfg.dram_coord[b & 7u], gr.up_dram_addr + (b >> 3) * kUpBlkBytes, TT_DEC_L1_W_STAGE_ADDR,
                       kUpBlkBytes, 0u);
        prefetched_up = true;
        const uint32_t norm4 = TT_DEC_L1_SCRATCH_ADDR + 0x200u;
        auto *np = (uint32_t *)norm4;
        const uint32_t col_off = (blk0 + b) * 32u;
        for (uint32_t st_i = 0u; st_i < 4u; ++st_i) {
            const auto *sp = (const uint32_t *)(TT_DEC_L1_GR_NORM_ADDR + st_i * 5120u + col_off);
            for (uint32_t w = 0u; w < 8u; ++w) {
                np[st_i * 8u + w] = sp[w];
            }
        }
    }

    // 1. Run 5 K-parts of down_proj + inject (K=2048 BFP8-LoFi).
    // Partials live at SCRATCH_ADDR + 0x4000 + (local_s / nh) * 320 + part * 64.
    const uint32_t parts_base = TT_DEC_L1_SCRATCH_ADDR + 0x4000u;
    for (uint32_t t = h; t < total_parts; t += nh) {
        const uint32_t part = t / s_cnt;
        const uint32_t ls = t - part * s_cnt;
        const uint32_t slot = (t == h && prefetched_down) ? 0u : 1u;
        const uint32_t stage = TT_DEC_L1_W_STAGE_ADDR + slot * TT_DEC_W_SLOT_STRIDE;
        if (!(t == h && prefetched_down)) {
            noc_read_async(g_cfg.dram_coord[t & 7u], gr.down_dram_addr + (t >> 3) * kPartBytes, stage, kPartBytes,
                           slot);
        }
        noc_wait_id(NOC0_BASE, slot);
        const uint32_t x_off = TT_DEC_L1_GR_NORM_ADDR + part * 4096u;
        mvmul_setup_row1(TT_Q38_WFMT_BFP8, 128u, x_off, true);
        const uint32_t out_tmp = TT_DEC_L1_SCRATCH_ADDR + (t / nh) * 64u;
        mvmul_strip_row1<false>(stage, out_tmp, 128u, TT_Q38_WFMT_BFP8);

        const uint32_t owner_h = ls % nh;
        const uint32_t owner_slot = ls / nh;
        const uint32_t dst_p = parts_base + (owner_slot * 5u + part) * 64u;
        if (owner_h == h) {
            auto *dp = (float *)dst_p;
            const auto *sp = (const float *)out_tmp;
            for (uint32_t i = 0u; i < 16u; ++i) {
                dp[i] = sp[i];
            }
        } else {
            post_sequenced(g_cfg.helper_coords[owner_h], dst_p, out_tmp, 64u,
                           TT_DEC_L1_HANDOFF_ADDR + (owner_slot * 5u + part) * 16u, r_ctrl);
        }
    }

    // Owner helpers sum 5 partials -> SiLU(x * 0.25) for strips < 20, FP32 inject[4] for strip 20 -> round_contribute!
    for (uint32_t ls = h; ls < s_cnt; ls += nh) {
        const uint32_t owner_slot = ls / nh;
        for (uint32_t p = 0u; p < 5u; ++p) {
            const uint32_t src_h = (p * s_cnt + ls) % nh;
            if (src_h != h) {
                wait_exact(TT_DEC_L1_HANDOFF_ADDR + (owner_slot * 5u + p) * 16u, r_ctrl);
            }
        }
        const uint32_t sum_l1 = TT_DEC_L1_SCRATCH_ADDR + 0x0800u;
        auto *sum = (float *)sum_l1;
        const auto *p0 = (const float *)(parts_base + owner_slot * 5u * 64u);
        for (uint32_t i = 0u; i < 16u; ++i) {
            sum[i] = p0[i] + p0[16u + i] + p0[32u + i] + p0[48u + i] + p0[64u + i];
        }
        const uint32_t out32 = TT_DEC_L1_SCRATCH_ADDR + 0x1000u + owner_slot * 64u;
        if (first_s + ls < 20u) {
            sfpu_silu_mul_16_bf16(sum_l1, 0u, 0.25f, out32);
        } else {
            auto *dp = (float *)out32;
            for (uint32_t i = 0u; i < 4u; ++i) {
                dp[i] = sum[i];
            }
            for (uint32_t i = 4u; i < 8u; ++i) {
                dp[i] = 0.0f;
            }
        }
        round_contribute(out32, TT_DEC_L1_ROUND_STAGE_ADDR + ls * 32u, 32u, ls, r_ctrl);
    }

    if (!disjoint_up && h < blocks && !prefetched_up) {
        noc_read_async(g_cfg.dram_coord[h & 7u], gr.up_dram_addr + (h >> 3) * kUpBlkBytes, TT_DEC_L1_W_STAGE_ADDR,
                       kUpBlkBytes, 0u);
        prefetched_up = true;
    }
    wait_round(r_ctrl);

    // 2. Run fused up_proj (4 strips K=320 BFP8-LoFi directly into Dst) + SFPU 4-stream mix -> 32 B BF16!
    if (disjoint_up) {
        if (h >= 32u && h < 72u) {
            const uint32_t b = h - 32u;
            noc_wait_id(NOC0_BASE, 0u);
            const uint32_t mix_out = TT_DEC_L1_SCRATCH_ADDR + 0x1000u;
            gr_up_proj_and_mix_16(TT_DEC_L1_W_STAGE_ADDR, TT_DEC_L1_SCRATCH_ADDR + 0x200u, mix_out);
            round_contribute(mix_out, TT_DEC_L1_ROUND_STAGE_ADDR + b * 32u, 32u, b, r_mix);
        }
        // Helpers 0..31 & 72..111 reach prefetch_next() IMMEDIATELY after r_ctrl (overlapped with up_proj + r_mix)!
        prefetch_next();
    } else {
        for (uint32_t b = h; b < blocks; b += nh) {
            const uint32_t slot = (b == h && prefetched_up) ? 0u : 1u;
            const uint32_t stage = TT_DEC_L1_W_STAGE_ADDR + slot * TT_DEC_W_SLOT_STRIDE;
            if (!(b == h && prefetched_up)) {
                noc_read_async(g_cfg.dram_coord[b & 7u], gr.up_dram_addr + (b >> 3) * kUpBlkBytes, stage, kUpBlkBytes,
                               slot);
            }
            const uint32_t norm4 = TT_DEC_L1_SCRATCH_ADDR + 0x200u;
            auto *np = (uint32_t *)norm4;
            const uint32_t col_off = (blk0 + b) * 32u;
            for (uint32_t st_i = 0u; st_i < 4u; ++st_i) {
                const auto *sp = (const uint32_t *)(TT_DEC_L1_GR_NORM_ADDR + st_i * 5120u + col_off);
                for (uint32_t w = 0u; w < 8u; ++w) {
                    np[st_i * 8u + w] = sp[w];
                }
            }
            noc_wait_id(NOC0_BASE, slot);
            const uint32_t mix_out = TT_DEC_L1_SCRATCH_ADDR + 0x1000u + (b / nh) * 64u;
            gr_up_proj_and_mix_16(stage, norm4, mix_out);
            round_contribute(mix_out, TT_DEC_L1_ROUND_STAGE_ADDR + b * 32u, 32u, b, r_mix);
        }
        prefetch_next();
    }
    wait_round(r_mix);
}

} // namespace q38dec
