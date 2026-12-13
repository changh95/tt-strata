// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full zero-transpose multi-row (R = 1..32) `run_gr_step` for `brisc_qwen38_batch_mtp.cpp`.
#pragma once

#include "qwen38_bm_gr_mix.h"

namespace q38bm {

// Prefetch target for `run_gr_step` (non-template -> avoids 10x ~8 KB code duplication!).
enum GrPfKind : uint32_t {
    GR_PF_NONE = 0u,
    GR_PF_PROJ = 1u,
    GR_PF_MOE_RTR = 2u,
    GR_PF_LM_HEAD = 3u
};

[[gnu::noinline, gnu::optimize("Os")]] static void gr_do_prefetch(uint32_t pf_kind, uint32_t pf_dram,
                                                                  uint32_t pf_strips, uint32_t pf_sb,
                                                                  uint32_t pf_dram2 = 0u, uint32_t pf_sb2 = 0u) {
    if (pf_kind == GR_PF_NONE || g_cfg.is_lead)
        return;
    const uint32_t h = g_cfg.helper_idx;
    if (h < pf_strips) {
        noc_read_async(g_cfg.dram_coord[h & 7u], pf_dram + (h >> 3) * pf_sb, TT_BM_L1_W_PREFETCH_ADDR, pf_sb,
                       ID_PREFETCH);
    } else if (pf_kind == GR_PF_MOE_RTR && pf_dram2 != 0u && g_cfg.num_helpers >= 112u && h >= 92u && h < 112u) {
        const uint32_t ss = h - 92u;
        noc_read_async(g_cfg.dram_coord[ss & 7u], pf_dram2 + (ss >> 3) * pf_sb2, TT_BM_L1_W_PREFETCH_ADDR, pf_sb2,
                       ID_PREFETCH);
    }
}

// Wait for both NOC0 and NOC1 when `gr_pull_kpart_group` splits 14 reads across dual-NoC!
static inline void gr_wait_kpart_group(uint32_t rd_noc, uint32_t rd_id) {
    noc_wait_id(rd_noc, rd_id);
    if (gr32_enabled() && g_cfg.is_silicon) {
        noc_wait_id((rd_noc == NOC0_BASE) ? NOC1_BASE : NOC0_BASE, rd_id);
    }
}
// 64-core parallel GR Write + SumSq + symmetric 2-half dual-NoC tree inv_rms + 1-chunk RMSNorm
// (8 Leads + 56 Helpers 56..111, 10 strips = 160 dims/core!).
[[gnu::noinline]] static void gr32_run_norm_owner(const BmGrDesc &gr, uint32_t rows, bool do_write,
                                                  const float *prev_inj, uint32_t gr_cache_idx, uint32_t r_norm,
                                                  bool down_prefetched) {
    const bool row1 = (rows == 1u);
    const uint32_t ng = row1 ? 1u : ((rows + 7u) >> 3);
    uint32_t s = 0u, q = 0u;
    gr32_my_sq(s, q);
    const bool is_lead_q = (q == 0u || q == 8u);
    const bool cached_nw = is_lead_q && (gr_cache_idx < 100u);
    const bool nw_prefetched = (!cached_nw && down_prefetched && !is_lead_q);
    const uint32_t h_base = gr32_hres_addr(q);
    const uint32_t n_base = gr32_norm_addr(q);
    const uint32_t tmp_l1 = gr32_tmp_addr(q);
    const uint32_t peer_rx = tmp_l1 + 0x400u; // 8 x 128 B = 1024 B (0x400..0x800: 7 helpers + peer Lead!)
    const uint32_t peer_tx = tmp_l1 + 0x800u; // 128 B (0x800..0x880)
    const uint32_t ir_tx = tmp_l1 + 0x880u;   // 128 B on Leads (0x880..0x900)
    const uint32_t nw_l1 =
        cached_nw ? (TT_BM_L1_LEAD_HCNW_ADDR + gr_cache_idx * 384u) : (is_lead_q ? (tmp_l1 + 0x900u) : gr32_nw_addr(q));
    if (!cached_nw && !nw_prefetched) {
        noc_read_async(g_cfg.dram_coord[s], gr.hc_norm_addr + q * 320u, nw_l1, 320u, 10u);
    }

    float sq_all[TT_BM_MAX_ROWS]{};
    const bool keep10 = (!row1 && ng == 1u);
    if (row1) {
        const float cf = do_write ? (2.0f * q38_sigmoid(0.25f * prev_inj[s])) : 0.0f;
        sq_all[0] = gr64_write_sumsq_r1(h_base, TT_BM_L1_X_ACT_ADDR + q * 320u, cf, do_write, tmp_l1);
    } else if (ng == 1u) {
        float cf[8]{};
        if (do_write) {
            for (uint32_t r = 0u; r < rows; ++r)
                cf[r] = prev_inj[r * 4u + s];
        }
        sfpu_gr_write_sumsq_half_r8(h_base, TT_BM_L1_X_ACT_ADDR + q * 2560u, cf, do_write, rows, tmp_l1, sq_all, 10u,
                                    keep10, true);
    } else {
        sfpu_gr_write_sumsq_groups_r8(h_base, TT_BM_L1_X_ACT_ADDR, q * 2560u, prev_inj, s, do_write, rows, ng, tmp_l1,
                                      sq_all);
    }

    // Symmetric 2-half dual-NoC tree across 16 slices of stream s (max fan-in 7, 1 peer exchange q=0 <-> q=8!):
    // Overlap Phase-2 SFPU setup + norm replays + nw broadcast 100% behind the tree on ALL 64 cores (Leads + Leaves,
    // BOTH ng==1 and ng>1!), preserving live Dst[0..79] for group ng-1!
    float ir_all[TT_BM_MAX_ROWS]{};
    const uint32_t vec_b = rows * 4u;
    bool nw_waited = cached_nw;
    bool nw0_prepped = false;
    auto prep_phase2_nw = [&]() {
        if (do_write)
            wait_tensix(WAIT_PACK);
        if (!nw_waited) {
            noc_wait_id(NOC0_BASE, nw_prefetched ? 11u : 10u);
            auto *nw_pad = (uint32_t *)(nw_l1 + 320u);
            for (uint32_t w = 0u; w < 16u; ++w)
                nw_pad[w] = 0u;
            FENCE_L1();
            nw_waited = true;
        }
        sfpu_setup_f32(true);
        sfpu_gr_record_norm_replays((ng > 1u) || (rows > 4u));
        sfpu_gr_bcast_nw_dst128(nw_l1, 0u, 10u);
        wait_tensix(WAIT_SFPU);
        sfpu_restore_unpack_f32();
        nw0_prepped = true;
    };
    if (is_lead_q) {
        if (!row1) {
            prep_phase2_nw();
        }
        float tot[TT_BM_MAX_ROWS];
        for (uint32_t r = 0u; r < rows; ++r)
            tot[r] = sq_all[r];
        for (uint32_t p = 1u; p <= 7u; ++p) {
            wait_exact(TT_BM_L1_HANDOFF_ADDR + p * 16u, r_norm);
            const auto *rp_p = (const float *)(peer_rx + (p - 1u) * 128u);
            for (uint32_t r = 0u; r < rows; ++r)
                tot[r] += rp_p[r];
        }
        auto *tp = (float *)peer_tx;
        for (uint32_t r = 0u; r < rows; ++r)
            tp[r] = tot[r];
        FENCE_L1();
        const uint32_t peer_q = 8u - q;
        const uint32_t p_noc = (g_cfg.is_silicon && (q != 0u)) ? NOC1_BASE : NOC0_BASE;
        post_sequenced_on(p_noc, gr32_owner_coord(s, peer_q), gr32_tmp_addr(peer_q) + 0x780u, peer_tx, vec_b,
                          TT_BM_L1_HANDOFF_ADDR + 8u * 16u, r_norm);
        wait_exact(TT_BM_L1_HANDOFF_ADDR + 8u * 16u, r_norm);
        auto *ip = (float *)ir_tx;
        const auto *rp = (const float *)(peer_rx + 7u * 128u);
        for (uint32_t r = 0u; r < rows; ++r) {
            const float ir = q38_rsqrtf((tp[r] + rp[r]) * (1.0f / float(TT_Q38_DIM)) + kRmsEps);
            ir_all[r] = ir;
            ip[r] = ir;
        }
        FENCE_L1();
        post_seq_prime(r_norm);
        for (uint32_t k = 1u; k <= 7u; ++k) {
            const uint32_t dst_q = q + k;
            const uint32_t noc = (g_cfg.is_silicon && (k & 1u)) ? NOC1_BASE : NOC0_BASE;
            post_sequenced_primed_on(noc, gr32_owner_coord(s, dst_q), gr32_tmp_addr(dst_q) + 0x400u, ir_tx, vec_b,
                                     TT_BM_L1_HANDOFF_ADDR + 9u * 16u);
        }
    } else {
        auto *tp = (float *)peer_tx;
        for (uint32_t r = 0u; r < rows; ++r)
            tp[r] = sq_all[r];
        FENCE_L1();
        const uint32_t par_q = (q < 8u) ? 0u : 8u;
        const uint32_t slot = q - par_q; // 1..7
        const uint32_t noc = (g_cfg.is_silicon && (slot & 1u)) ? NOC1_BASE : NOC0_BASE;
        post_sequenced_on(noc, gr32_owner_coord(s, par_q), gr32_tmp_addr(par_q) + 0x400u + (slot - 1u) * 128u, peer_tx,
                          vec_b, TT_BM_L1_HANDOFF_ADDR + slot * 16u, r_norm);
        if (!row1) {
            prep_phase2_nw();
        }
        wait_exact(TT_BM_L1_HANDOFF_ADDR + 9u * 16u, r_norm);
        const auto *rp = (const float *)peer_rx;
        for (uint32_t r = 0u; r < rows; ++r)
            ir_all[r] = rp[r];
    }

    if (!nw_waited) {
        noc_wait_id(NOC0_BASE, nw_prefetched ? 11u : 10u);
        auto *nw_pad = (uint32_t *)(nw_l1 + 320u);
        for (uint32_t w = 0u; w < 16u; ++w)
            nw_pad[w] = 0u;
        FENCE_L1();
    }
    if (row1) {
        gr64_norm_r1(h_base, nw_l1, n_base, ir_all[0]);
    } else if (ng == 1u) {
        sfpu_gr_norm_half_r8(h_base, nw_l1, n_base, ir_all, rows, tmp_l1, 10u, keep10, nw0_prepped);
    } else {
        sfpu_gr_norm_groups_r8(h_base, nw_l1, n_base, ir_all, rows, ng, tmp_l1, nw0_prepped, true);
    }
    // 2-level completion barrier (max fan-in = 7 at every Lead + 7 Leads -> Lead 0; empirically -0.03 ms vs flat
    // 63-to-1!)
    if (!is_lead_q) {
        const uint32_t par_q = (q < 8u) ? 0u : 8u;
        const uint32_t slot = q - par_q; // 1..7
        const uint32_t noc = (g_cfg.is_silicon && (slot & 1u)) ? NOC1_BASE : NOC0_BASE;
        post_sequenced_on(noc, gr32_owner_coord(s, par_q), 0u, 0u, 0u, TT_BM_L1_HANDOFF_ADDR + (10u + slot) * 16u,
                          r_norm);
    } else {
        for (uint32_t p = 1u; p <= 7u; ++p)
            wait_exact(TT_BM_L1_HANDOFF_ADDR + (10u + p) * 16u, r_norm);
        if (g_cfg.core_idx > 0u) {
            round_contribute(0u, 0u, 0u, g_cfg.core_idx, r_norm);
        } else {
            for (uint32_t l = 1u; l < 8u; ++l)
                wait_exact(TT_BM_L1_ROUND_SEQ_ADDR + l * 16u, r_norm);
            round_release(r_norm);
        }
    }
}
// Cold 1-lead ttsim GR Write + RMSNorm fallback (never runs on 480c silicon).
[[gnu::noinline, gnu::optimize("Os")]] static void gr_run_norm_ttsim(const BmGrDesc &gr, uint32_t rows, bool row1,
                                                                     uint32_t ng, bool do_write, const float *prev_inj,
                                                                     uint32_t ttsim_hres_dram, uint32_t ttsim_norm_dram,
                                                                     uint32_t r_norm) {
    const uint32_t nw_l1 = TT_BM_L1_LEAD_HCNW_ADDR;
    const uint32_t tmp_l1 = TT_BM_L1_LEAD_GR_TMP_ADDR;
    for (uint32_t s = 0u; s < 4u; ++s) {
        noc_read_sync(g_cfg.dram_coord[s], gr.hc_norm_addr, nw_l1, 5120u);
        if (row1) {
            const float cf = do_write ? (2.0f * q38_sigmoid(0.25f * prev_inj[s])) : 0.0f;
            const uint32_t h0 = TT_BM_L1_LEAD_HRES_ADDR + s * 10240u;
            const float s0 = sfpu_gr_write_sumsq_half_r1(h0, TT_BM_L1_X_ACT_ADDR, cf, do_write, tmp_l1);
            const float s1 = sfpu_gr_write_sumsq_half_r1(h0 + 5120u, TT_BM_L1_X_ACT_ADDR + 2560u, cf, do_write, tmp_l1);
            const float ir = q38_rsqrtf((s0 + s1) * (1.0f / float(TT_Q38_DIM)) + kRmsEps);
            sfpu_gr_norm_half_r1(nw_l1 + 2560u, TT_BM_L1_LEAD_NORM_ADDR + (s * 2u + 1u) * 2560u, ir);
            (void)sfpu_gr_write_sumsq_half_r1(h0, TT_BM_L1_X_ACT_ADDR, 0.0f, false, tmp_l1);
            sfpu_gr_norm_half_r1(nw_l1, TT_BM_L1_LEAD_NORM_ADDR + (s * 2u) * 2560u, ir);
        } else {
            float sq0[TT_BM_MAX_ROWS]{}, sq1[TT_BM_MAX_ROWS]{}, ir[TT_BM_MAX_ROWS]{};
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
                float cf[8]{};
                if (do_write) {
                    for (uint32_t r = 0u; r < ar; ++r) {
                        cf[r] = 2.0f * q38_sigmoid(0.25f * prev_inj[(g * 8u + r) * 4u + s]);
                    }
                }
                for (uint32_t half = 0u; half < 2u; ++half) {
                    const uint32_t dram_off = (g * 2u + half) * 40960u;
                    noc_read_sync(g_cfg.dram_coord[s], ttsim_hres_dram + dram_off, TT_BM_L1_LEAD_HRES_ADDR, 40960u);
                    sfpu_gr_write_sumsq_half_r8(TT_BM_L1_LEAD_HRES_ADDR,
                                                TT_BM_L1_X_ACT_ADDR + g * TT_BM_X_GROUP_STRIDE + half * 20480u, cf,
                                                do_write, ar, tmp_l1, (half ? sq1 : sq0) + g * 8u);
                    if (do_write) {
                        noc_write_sync(g_cfg.dram_coord[s], ttsim_hres_dram + dram_off, TT_BM_L1_LEAD_HRES_ADDR,
                                       40960u);
                    }
                }
            }
            for (uint32_t r = 0u; r < rows; ++r) {
                ir[r] = q38_rsqrtf((sq0[r] + sq1[r]) * (1.0f / float(TT_Q38_DIM)) + kRmsEps);
            }
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
                for (uint32_t half = 0u; half < 2u; ++half) {
                    noc_read_sync(g_cfg.dram_coord[s], ttsim_hres_dram + (g * 2u + half) * 40960u,
                                  TT_BM_L1_LEAD_HRES_ADDR, 40960u);
                    sfpu_gr_norm_half_r8(TT_BM_L1_LEAD_HRES_ADDR, nw_l1 + half * 2560u, TT_BM_L1_LEAD_NORM_ADDR,
                                         ir + g * 8u, ar, tmp_l1);
                    noc_write_sync(g_cfg.dram_coord[s], ttsim_norm_dram + (g * 2u + half) * 20480u,
                                   TT_BM_L1_LEAD_NORM_ADDR, 20480u);
                }
            }
        }
    }
    round_release(r_norm);
}

[[gnu::noinline, gnu::optimize("Os")]] static void
gr_run_up_fallback(const BmGrDesc &gr, uint32_t h, uint32_t work_nh, uint32_t blocks, uint32_t blk0, uint32_t rows,
                   uint32_t ng, bool row1, bool prefetched_up, uint32_t ttsim_norm_dram, uint32_t norm4_base,
                   uint32_t ctrl_out_base, uint32_t ctrl_g_b, uint32_t mix_dst_root, uint32_t mix_stride,
                   uint32_t mix_chip_g_b, uint32_t r_mix) {
    constexpr uint32_t kUpBlkBytes = 4u * 320u * 17u;
    const uint32_t sb = row1 ? 32u : 256u;
    const uint32_t mix_out = TT_BM_L1_SCRATCH_ADDR + 0x4000u;
    for (uint32_t b = h; b < blocks; b += work_nh) {
        const uint32_t slot = (b == h && prefetched_up) ? 0u : 1u;
        const uint32_t stage = TT_BM_L1_W_STAGE_ADDR + slot * TT_BM_W_SLOT_STRIDE;
        if (!(b == h && prefetched_up)) {
            noc_read_async(g_cfg.dram_coord[b & 7u], gr.up_dram_addr + (b >> 3) * kUpBlkBytes, stage, kUpBlkBytes,
                           slot);
        }
        const uint32_t gblk = blk0 + b;
        const uint32_t half = (gblk >= 80u) ? 1u : 0u;
        const uint32_t lst = gblk - half * 80u;
        uint32_t infl = 0u;
        for (uint32_t g = 0u; g < ng; ++g) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (row1) {
                    noc_read_async(g_cfg.root_noc0, TT_BM_L1_LEAD_NORM_ADDR + (s * 2u + half) * 2560u + lst * 32u,
                                   norm4_base + s * 32u, 32u, ID_SYNC);
                } else {
                    noc_read_async(g_cfg.dram_coord[s], ttsim_norm_dram + (g * 2u + half) * 20480u + lst * 256u,
                                   norm4_base + g * (4u * 256u) + s * 256u, 256u, ID_SYNC);
                }
                if (++infl == 8u) {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    infl = 0u;
                }
            }
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        noc_wait_id(NOC0_BASE, slot);
        FENCE();
        noc_wait_wr_sent(NOC0_BASE, 0u);
        if (g_cfg.is_silicon)
            noc_wait_wr_sent(NOC1_BASE, 0u);
        for (uint32_t g = 0u; g < ng; ++g) {
            const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
            gr_up_proj_mix_group(stage, ctrl_out_base + g * ctrl_g_b, norm4_base + g * (4u * sb), mix_out + g * sb, ar,
                                 row1);
        }
        const uint32_t noc = (g_cfg.is_silicon && (b & 1u)) ? NOC1_BASE : NOC0_BASE;
        for (uint32_t g = 0u; g + 1u < ng; ++g) {
            noc_write_async_on(noc, g_cfg.root_noc0,
                               mix_dst_root + g_cfg.chip_idx * mix_stride + g * mix_chip_g_b + b * sb, mix_out + g * sb,
                               sb, 0u);
        }
        post_sequenced_on(noc, g_cfg.root_noc0,
                          mix_dst_root + g_cfg.chip_idx * mix_stride + (ng - 1u) * mix_chip_g_b + b * sb,
                          mix_out + (ng - 1u) * sb, sb, TT_BM_L1_ROUND_SEQ_ADDR + b * 16u, r_mix);
    }
}

// `prev_inj` is [R][4] FP32 (row-major: row r, stream s at prev_inj[r*4 + s]); `out_inj` receives new [R][4] FP32!
// On 1-lead ttsim, `ttsim_hres_dram` / `ttsim_norm_dram` provide DRAM backing for H_res & norm_out when R > 1.
[[gnu::noinline, gnu::optimize("Os")]] static void
gr_root_ag_mcast(uint32_t total_s, uint32_t s_cnt, uint32_t rows, uint32_t ng, uint32_t blocks, uint32_t ctrl_st_b,
                 uint32_t ctrl_chip_g_b, uint32_t ctrl_stride, uint32_t ctrl_out_base, uint32_t mix_chip_g_b,
                 uint32_t mix_stride, uint32_t r_ctrl, uint32_t r_mix) {
    bm_ring_ag_prime(TT_BM_L1_SUB_BUF_ADDR, ctrl_stride);
    round_collect(s_cnt, r_ctrl);
    if (ng == 1u && bm_p2p_use(ctrl_stride)) {
        bm_p2p_gr_ctrl_ng1(TT_BM_L1_SUB_BUF_ADDR, ctrl_stride, total_s, ctrl_st_b, ctrl_out_base, rows);
    } else {
        if (g_cfg.num_chips > 1u) {
            bm_ring_ag_root(TT_BM_L1_SUB_BUF_ADDR, ctrl_stride);
        }
        const uint32_t ctrl_g_b = 20u * ctrl_st_b;
        const uint32_t inj_off = ng * ctrl_g_b;
        if (g_cfg.is_silicon && ng > 1u) {
            // Coalesce 16 small [c][g] pieces via async NOC1 self-DMA overlapped with inj pack -> 1 contiguous mcast!
            for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
                const uint32_t c0 = (total_s * c) / g_cfg.num_chips;
                const uint32_t c1 = (total_s * (c + 1u)) / g_cfg.num_chips;
                const uint32_t n_ctrl = (c1 > 20u ? 20u : c1) - c0;
                if (n_ctrl > 0u) {
                    for (uint32_t g = 0u; g < ng; ++g) {
                        noc_write_1_on(NOC1_BASE, g_my_noc1, ctrl_out_base + g * ctrl_g_b + c0 * ctrl_st_b,
                                       TT_BM_L1_SUB_BUF_ADDR + c * ctrl_stride + g * ctrl_chip_g_b, n_ctrl * ctrl_st_b,
                                       0u);
                    }
                }
            }
            if (total_s > 20u) {
                const uint32_t lc = g_cfg.num_chips - 1u;
                const uint32_t c0 = (total_s * lc) / g_cfg.num_chips;
                auto *ip = (float *)(ctrl_out_base + inj_off);
                for (uint32_t g = 0u; g < ng; ++g) {
                    const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
                    const auto *sp = (const float *)(TT_BM_L1_SUB_BUF_ADDR + lc * ctrl_stride + g * ctrl_chip_g_b +
                                                     (20u - c0) * ctrl_st_b);
                    for (uint32_t r = 0u; r < ar; ++r) {
                        for (uint32_t st = 0u; st < 4u; ++st)
                            ip[(g * 8u + r) * 4u + st] = sp[r * 4u + st];
                    }
                }
            }
            noc_wait_id(NOC1_BASE, 0u);
            FENCE_L1();
            mcast_all_src_dst(ctrl_out_base, ctrl_out_base, inj_off + ((total_s > 20u) ? (rows * 16u) : 0u));
        } else {
            mcast_all_begin(false);
            for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
                const uint32_t c0 = (total_s * c) / g_cfg.num_chips;
                const uint32_t c1 = (total_s * (c + 1u)) / g_cfg.num_chips;
                const uint32_t n_ctrl = (c1 > 20u ? 20u : c1) - c0;
                for (uint32_t g = 0u; g < ng; ++g) {
                    if (n_ctrl > 0u) {
                        mcast_all_piece(TT_BM_L1_SUB_BUF_ADDR + c * ctrl_stride + g * ctrl_chip_g_b,
                                        ctrl_out_base + g * ctrl_g_b + c0 * ctrl_st_b, n_ctrl * ctrl_st_b);
                    }
                    if (c1 > 20u) {
                        const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
                        const auto *sp = (const float *)(TT_BM_L1_SUB_BUF_ADDR + c * ctrl_stride + g * ctrl_chip_g_b +
                                                         (20u - c0) * ctrl_st_b);
                        auto *ip = (float *)(ctrl_out_base + inj_off);
                        for (uint32_t r = 0u; r < ar; ++r) {
                            for (uint32_t st = 0u; st < 4u; ++st)
                                ip[(g * 8u + r) * 4u + st] = sp[r * 4u + st];
                        }
                    }
                }
            }
            if (total_s > 20u) {
                mcast_all_src_dst(ctrl_out_base + inj_off, ctrl_out_base + inj_off, rows * 16u);
            }
        }
    }
    round_release(r_ctrl);

    bm_ring_ag_prime((ng == 1u) ? TT_BM_L1_X_ACT_ADDR : TT_BM_L1_SUB_BUF_ADDR, mix_stride);
    round_collect(blocks, r_mix);
    if (ng == 1u) {
        bm_ag_and_mcast_root(TT_BM_L1_X_ACT_ADDR, mix_stride);
    } else {
        bm_ag_and_mcast_groups_root(mix_stride, ng, mix_chip_g_b);
    }
    round_release(r_mix);
    wait_round(r_mix);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_gr_step(const BmGrDesc &gr, uint32_t rows, bool do_write, const float *prev_inj,
                                   float *out_inj, uint32_t pf_kind = GR_PF_NONE, uint32_t pf_dram = 0u,
                                   uint32_t pf_strips = 0u, uint32_t pf_sb = 0u, uint32_t gr_cache_idx = 0xFFFFFFFFu,
                                   bool down_prefetched = false, uint32_t ttsim_hres_dram = 0u,
                                   uint32_t ttsim_norm_dram = 0u, uint32_t pf_dram2 = 0u, uint32_t pf_sb2 = 0u) {
    const uint32_t r_norm = ++g_round;
    const uint32_t r_ctrl = ++g_round;
    const uint32_t r_mix = ++g_round;

    const bool row1 = (rows == 1u);
    const uint32_t ng = row1 ? 1u : ((rows + 7u) >> 3);
    const uint32_t total_s = gr.down_strips;
    const uint32_t first_s = (total_s * g_cfg.chip_idx) / g_cfg.num_chips;
    const uint32_t end_s = (total_s * (g_cfg.chip_idx + 1u)) / g_cfg.num_chips;
    const uint32_t s_cnt = end_s - first_s;
    const uint32_t total_parts = s_cnt * 5u;
    const uint32_t blocks = 160u / g_cfg.num_chips;
    const uint32_t blk0 = g_cfg.chip_idx * blocks;
    constexpr uint32_t kPartBytes = 2048u * 17u;
    constexpr uint32_t kUpBlkBytes = 4u * 320u * 17u;

    // Padded per-chip ERISC1 strides (multiples of 256 B); group-major ctrl layout -> ZERO BRISC repack on Root!
    const uint32_t max_scnt = (total_s + g_cfg.num_chips - 1u) / g_cfg.num_chips;
    const uint32_t ctrl_st_b = row1 ? 32u : 256u;
    const uint32_t ctrl_chip_g_b = max_scnt * ctrl_st_b; // bytes per group per chip (<= 6*256 = 1536 B!)
    const uint32_t ctrl_stride = (ng * ctrl_chip_g_b + 255u) & ~255u;
    const uint32_t ctrl_out_base = TT_BM_L1_SUB_BUF_ADDR + 0x50000u; // [G][20][8][16] + [R][4] inj!
    const uint32_t mix_blk_b = row1 ? 32u : 256u;
    const uint32_t mix_chip_g_b = blocks * mix_blk_b;
    const uint32_t mix_stride = ng * mix_chip_g_b;

    if (g_cfg.is_lead) {
        if (gr32_enabled()) {
            gr32_run_norm_owner(gr, rows, do_write, prev_inj, gr_cache_idx, r_norm, down_prefetched);
        } else if (g_cfg.core_idx == 0u) {
            gr_run_norm_ttsim(gr, rows, row1, ng, do_write, prev_inj, ttsim_hres_dram, ttsim_norm_dram, r_norm);
        }

        // Global Round 1 & 2: ERISC1 AG controls + mix -> batched hardware scatter-mcast!
        if (g_cfg.core_idx == 0u) {
            gr_root_ag_mcast(total_s, s_cnt, rows, ng, blocks, ctrl_st_b, ctrl_chip_g_b, ctrl_stride, ctrl_out_base,
                             mix_chip_g_b, mix_stride, r_ctrl, r_mix);
        } else {
            wait_round(r_mix);
        }
        if (out_inj && total_s > 20u) {
            const uint32_t ctrl_g_b = row1 ? (20u * 32u) : (20u * 256u);
            const auto *ip = (const float *)(ctrl_out_base + ng * ctrl_g_b);
            for (uint32_t i = 0u; i < rows * 4u; ++i) {
                out_inj[i] = ip[i];
            }
        }
        return;
    }

    // Helpers: on gr64 silicon, Helpers 56..111 own H_res slices; down_proj uses 0..29 (work_nh=56),
    // while disjoint_up uses 33..72 (b=0 on h=72 -> 72&7==0! Frees h=32 to prefetch MoE router[32] 3.5 us early!).
    const uint32_t h = g_cfg.helper_idx;
    const uint32_t nh = g_cfg.num_helpers;
    const bool is_owner = gr32_is_owner();
    const uint32_t work_nh = gr32_enabled() ? 56u : nh;
    const bool disjoint_up = (nh >= 73u && blocks == 40u && total_parts <= 32u);
    if (is_owner) {
        gr32_run_norm_owner(gr, rows, do_write, prev_inj, gr_cache_idx, r_norm, down_prefetched);
        if (!disjoint_up || h >= 73u) {
            wait_round(r_ctrl);
            if (out_inj && total_s > 20u) {
                const uint32_t ctrl_g_b = row1 ? (20u * 32u) : (20u * 256u);
                const auto *ip = (const float *)(ctrl_out_base + ng * ctrl_g_b);
                for (uint32_t i = 0u; i < rows * 4u; ++i)
                    out_inj[i] = ip[i];
            }
            gr_do_prefetch(pf_kind, pf_dram, pf_strips, pf_sb, pf_dram2, pf_sb2);
            wait_round(r_mix);
            return;
        }
    }
    const uint32_t kpart_x_base = TT_BM_L1_SCRATCH_ADDR + 0x8000u; // 2 x 32 KB ping-pong (fits < GDN_STATE!)
    bool prefetched_down = false, prefetched_up = false;
    if (!is_owner && h < total_parts) {
        if (!down_prefetched) {
            noc_read_async(g_cfg.dram_coord[h & 7u], gr.down_dram_addr + (h >> 3) * kPartBytes, TT_BM_L1_W_STAGE_ADDR,
                           kPartBytes, 0u);
        }
        prefetched_down = true;
        mvmul_setup(TT_Q38_WFMT_BFP8, 128u, kpart_x_base, true, row1);
    } else if (!is_owner && !disjoint_up && h < blocks) {
        noc_read_async(g_cfg.dram_coord[h & 7u], gr.up_dram_addr + (h >> 3) * kUpBlkBytes, TT_BM_L1_W_STAGE_ADDR,
                       kUpBlkBytes, 0u);
        prefetched_up = true;
    }

    wait_round(r_norm);

    // Disjoint up_proj helpers 33..72 (b = h==72 ? 0 : h-32 -> preserves h&7 == b&7 nearest DRAM channel!):
    const uint32_t norm4_base = TT_BM_L1_SCRATCH_ADDR + 0x2000u; // ng * 1024 B (<= 4 KB!)
    if (disjoint_up && h >= 33u && h < 73u) {
        const uint32_t b = (h == 72u) ? 0u : (h - 32u);
        noc_read_async(g_cfg.dram_coord[b & 7u], gr.up_dram_addr + (b >> 3) * kUpBlkBytes, TT_BM_L1_W_STAGE_ADDR,
                       kUpBlkBytes, 0u);
        prefetched_up = true;
        const uint32_t gblk = blk0 + b;
        const uint32_t sb = row1 ? 32u : 256u;
        uint32_t infl = 0u;
        if (gr32_enabled()) {
            const uint32_t q = gblk / 10u;
            const uint32_t lst = gblk - q * 10u;
            const uint32_t sl_g = row1 ? 320u : 2560u;
            const uint32_t n_addr = gr32_norm_addr(q);
            const uint32_t up_noc = (g_cfg.is_silicon && (b & 1u)) ? NOC1_BASE : NOC0_BASE;
            for (uint32_t g = 0u; g < ng; ++g) {
                for (uint32_t s = 0u; s < 4u; ++s) {
                    noc_read_async_on(up_noc, gr32_owner_coord(s, q), n_addr + g * sl_g + lst * sb,
                                      norm4_base + g * (4u * sb) + s * sb, sb, ID_SYNC);
                    if (++infl == 8u) {
                        noc_wait_id(up_noc, ID_SYNC);
                        infl = 0u;
                    }
                }
            }
        }
    }

    // 1. Run 5 K-parts of down_proj + inject: dual-NoC (NOC0 + NOC1) 32 KB group pulls overlapped with mvmul!
    const uint32_t parts_base = kpart_x_base + ((ng > 1u ? 2u : 1u) * 0x8000u);
    const uint32_t out_gstride = row1 ? 64u : 512u;
    const uint32_t part_out_b = ng * out_gstride;
    for (uint32_t t = h; t < total_parts; t += work_nh) {
        const uint32_t part = t / s_cnt;
        const uint32_t ls = t - part * s_cnt;
        const uint32_t slot = (t == h && prefetched_down) ? 0u : 1u;
        const uint32_t stage = TT_BM_L1_W_STAGE_ADDR + slot * TT_BM_W_SLOT_STRIDE;
        if (!(t == h && prefetched_down)) {
            noc_read_async(g_cfg.dram_coord[t & 7u], gr.down_dram_addr + (t >> 3) * kPartBytes, stage, kPartBytes,
                           slot);
        }
        const uint32_t rd_noc = (g_cfg.is_silicon && (t & 1u)) ? NOC1_BASE : NOC0_BASE;
        const uint32_t x_gstride = row1 ? 4096u : 32768u;
        gr_pull_kpart_group(part, 0u, kpart_x_base, row1, ttsim_norm_dram, 10u, rd_noc);
        noc_wait_id(NOC0_BASE, slot);
        mvmul_setup(TT_Q38_WFMT_BFP8, 128u, kpart_x_base, true, row1);
        const uint32_t owner_h = ls % work_nh;
        const uint32_t owner_slot = ls / work_nh;
        const uint32_t dst_p = parts_base + (owner_slot * 5u + part) * part_out_b;
        const uint32_t out_tmp = (owner_h == h) ? dst_p : (TT_BM_L1_SCRATCH_ADDR + (t / work_nh) * part_out_b);
        if (owner_h != h)
            noc_wait_wr_sent(NOC0_BASE, 0u);
        for (uint32_t g = 0u; g < ng; ++g) {
            const uint32_t xb_cur = kpart_x_base + (g & 1u) * x_gstride;
            gr_wait_kpart_group(rd_noc, 10u + (g & 1u));
            FENCE();
            if (g + 1u < ng) {
                gr_pull_kpart_group(part, g + 1u, kpart_x_base + ((g + 1u) & 1u) * x_gstride, row1, ttsim_norm_dram,
                                    10u + ((g + 1u) & 1u), rd_noc);
            }
            if (g_mvmul_cfg.x_addr != xb_cur) {
                set_base_pipelined(L1Base::Unpack1, xb_cur);
                g_mvmul_cfg.x_addr = xb_cur;
            }
            if (row1) {
                mvmul_strip<false, true>(stage, out_tmp, 128u, TT_Q38_WFMT_BFP8);
            } else {
                mvmul_strip<false, false>(stage, out_tmp + g * out_gstride, 128u, TT_Q38_WFMT_BFP8);
            }
        }
        if (owner_h != h) {
            const uint32_t p_noc = (g_cfg.is_silicon && (part & 1u)) ? NOC1_BASE : NOC0_BASE;
            post_sequenced_on(p_noc, g_cfg.helper_coords[owner_h], dst_p, out_tmp, part_out_b,
                              TT_BM_L1_HANDOFF_ADDR + (owner_slot * 5u + part) * 16u, r_ctrl);
        }
    }

    if (h < s_cnt)
        noc_wait_wr_sent(NOC0_BASE, 0u);
    for (uint32_t ls = h; ls < s_cnt; ls += work_nh) {
        const uint32_t owner_slot = ls / work_nh;
        for (uint32_t p = 0u; p < 5u; ++p) {
            if (((p * s_cnt + ls) % work_nh) != h) {
                wait_exact(TT_BM_L1_HANDOFF_ADDR + (owner_slot * 5u + p) * 16u, r_ctrl);
            }
        }
        const uint32_t out_s = TT_BM_L1_SCRATCH_ADDR + 0x4000u + owner_slot * (ng * ctrl_st_b);
        const uint32_t p0_base = parts_base + owner_slot * 5u * part_out_b;
        const uint32_t c_noc = (g_cfg.is_silicon && (ls & 1u)) ? NOC1_BASE : NOC0_BASE;
        if (first_s + ls < 20u) {
            sfpu_gr_sum5_silu_bf16(p0_base, part_out_b, out_gstride, out_s, ctrl_st_b, ng, rows, row1);
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t dst_g = out_s + g * ctrl_st_b;
                const uint32_t root_da =
                    TT_BM_L1_SUB_BUF_ADDR + g_cfg.chip_idx * ctrl_stride + g * ctrl_chip_g_b + ls * ctrl_st_b;
                if (g + 1u == ng) {
                    post_sequenced_on(c_noc, g_cfg.root_noc0, root_da, dst_g, ctrl_st_b,
                                      TT_BM_L1_ROUND_SEQ_ADDR + ls * 16u, r_ctrl);
                } else {
                    noc_write_1_on(c_noc, g_cfg.root_noc0, root_da, dst_g, ctrl_st_b, 0u);
                }
            }
        } else {
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
                const auto *p0 = (const float *)(p0_base + 0u * part_out_b + g * out_gstride);
                const auto *p1 = (const float *)(p0_base + 1u * part_out_b + g * out_gstride);
                const auto *p2 = (const float *)(p0_base + 2u * part_out_b + g * out_gstride);
                const auto *p3 = (const float *)(p0_base + 3u * part_out_b + g * out_gstride);
                const auto *p4 = (const float *)(p0_base + 4u * part_out_b + g * out_gstride);
                const uint32_t dst_g = out_s + g * ctrl_st_b;
                auto *dp = (float *)dst_g;
                for (uint32_t r = 0u; r < ar; ++r) {
                    for (uint32_t st = 0u; st < 4u; ++st) {
                        const uint32_t idx = r * 16u + st;
                        dp[r * 4u + st] = p0[idx] + p1[idx] + p2[idx] + p3[idx] + p4[idx];
                    }
                }
                FENCE_L1();
                const uint32_t root_da =
                    TT_BM_L1_SUB_BUF_ADDR + g_cfg.chip_idx * ctrl_stride + g * ctrl_chip_g_b + ls * ctrl_st_b;
                if (g + 1u == ng) {
                    post_sequenced_on(c_noc, g_cfg.root_noc0, root_da, dst_g, ctrl_st_b,
                                      TT_BM_L1_ROUND_SEQ_ADDR + ls * 16u, r_ctrl);
                } else {
                    noc_write_1_on(c_noc, g_cfg.root_noc0, root_da, dst_g, ctrl_st_b, 0u);
                }
            }
        }
    }

    if (!disjoint_up && h < blocks && !prefetched_up) {
        noc_read_async(g_cfg.dram_coord[h & 7u], gr.up_dram_addr + (h >> 3) * kUpBlkBytes, TT_BM_L1_W_STAGE_ADDR,
                       kUpBlkBytes, 0u);
        prefetched_up = true;
    }
    wait_round(r_ctrl);
    if (is_owner && out_inj && total_s > 20u) {
        const uint32_t ctrl_g_b = row1 ? (20u * 32u) : (20u * 256u);
        const auto *ip = (const float *)(ctrl_out_base + ng * ctrl_g_b);
        for (uint32_t i = 0u; i < rows * 4u; ++i)
            out_inj[i] = ip[i];
    }

    // 2. Run fused up_proj + 32-lane SFPU 4-stream mix (reading up_proj weights ONCE across all G groups!).
    const uint32_t ctrl_g_b = row1 ? (20u * 32u) : (20u * 256u);
    const uint32_t mix_dst_root = (ng == 1u) ? TT_BM_L1_X_ACT_ADDR : TT_BM_L1_SUB_BUF_ADDR;
    auto run_up_blk = [&](uint32_t b, uint32_t stage, uint32_t n4_addr) __attribute__((noinline)) {
        const uint32_t sb = row1 ? 32u : 256u;
        const uint32_t mix_out = TT_BM_L1_SCRATCH_ADDR + 0x4000u;
        noc_wait_wr_sent(NOC0_BASE, 0u);
        if (g_cfg.is_silicon)
            noc_wait_wr_sent(NOC1_BASE, 0u);
        for (uint32_t g = 0u; g < ng; ++g) {
            const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
            gr_up_proj_mix_group(stage, ctrl_out_base + g * ctrl_g_b, n4_addr + g * (4u * sb), mix_out + g * sb, ar,
                                 row1);
        }
        // Contribute each group g into chip_idx's contiguous [g][blocks] slot!
        const uint32_t noc = (g_cfg.is_silicon && (b & 1u)) ? NOC1_BASE : NOC0_BASE;
        for (uint32_t g = 0u; g + 1u < ng; ++g) {
            noc_write_1_on(noc, g_cfg.root_noc0, mix_dst_root + g_cfg.chip_idx * mix_stride + g * mix_chip_g_b + b * sb,
                           mix_out + g * sb, sb, 0u);
        }
        post_sequenced_on(noc, g_cfg.root_noc0,
                          mix_dst_root + g_cfg.chip_idx * mix_stride + (ng - 1u) * mix_chip_g_b + b * sb,
                          mix_out + (ng - 1u) * sb, sb, TT_BM_L1_ROUND_SEQ_ADDR + b * 16u, r_mix);
    };

    if (disjoint_up) {
        if (h >= 33u && h < 73u) {
            const uint32_t b = (h == 72u) ? 0u : (h - 32u);
            const uint32_t up_noc = (g_cfg.is_silicon && (b & 1u)) ? NOC1_BASE : NOC0_BASE;
            noc_wait_id(up_noc, ID_SYNC);
            noc_wait_id(NOC0_BASE, 0u);
            FENCE();
            run_up_blk(b, TT_BM_L1_W_STAGE_ADDR, norm4_base);
        }
        gr_do_prefetch(pf_kind, pf_dram, pf_strips, pf_sb, pf_dram2, pf_sb2);
    } else {
        gr_run_up_fallback(gr, h, work_nh, blocks, blk0, rows, ng, row1, prefetched_up, ttsim_norm_dram, norm4_base,
                           ctrl_out_base, ctrl_g_b, mix_dst_root, mix_stride, mix_chip_g_b, r_mix);
        gr_do_prefetch(pf_kind, pf_dram, pf_strips, pf_sb, pf_dram2, pf_sb2);
    }
    wait_round(r_mix);
}

// Apply pending GR Write (`H_res += 2*sigmoid(0.25*inj) * X_ACT`) directly in-place on Leads'/gr64 H_res!
[[gnu::noinline, gnu::optimize("Os")]] static void bm_apply_final_gr_write(uint32_t rows, const float *prev_inj,
                                                                           uint32_t ttsim_hres_dram) {
    const bool row1 = (rows == 1u);
    const uint32_t ng = row1 ? 1u : ((rows + 7u) >> 3);
    if (gr32_enabled()) {
        if (!gr32_is_owner()) return;
        uint32_t s = 0u, q = 0u;
        gr32_my_sq(s, q);
        const uint32_t h_base = gr32_hres_addr(q), tmp_l1 = gr32_tmp_addr(q);
        if (row1) {
            const float cf = 2.0f * q38_sigmoid(0.25f * prev_inj[s]);
            (void)gr64_write_sumsq_r1(h_base, TT_BM_L1_X_ACT_ADDR + q * 320u, cf, true, tmp_l1);
        } else {
            float dsq[8];
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
                float cf[8]{};
                for (uint32_t r = 0u; r < ar; ++r) cf[r] = 2.0f * q38_sigmoid(0.25f * prev_inj[(g * 8u + r) * 4u + s]);
                sfpu_gr_write_sumsq_half_r8(h_base + g * 5120u,
                                            TT_BM_L1_X_ACT_ADDR + g * TT_BM_X_GROUP_STRIDE + q * 2560u, cf, true, ar,
                                            tmp_l1, dsq, 10u);
            }
        }
        return;
    }
    if (!g_cfg.is_lead || g_cfg.core_idx != 0u) return;
    const uint32_t tmp_l1 = TT_BM_L1_LEAD_GR_TMP_ADDR;
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (row1) {
            const float cf = 2.0f * q38_sigmoid(0.25f * prev_inj[s]);
            const uint32_t h0 = TT_BM_L1_LEAD_HRES_ADDR + s * 10240u;
            (void)sfpu_gr_write_sumsq_half_r1(h0, TT_BM_L1_X_ACT_ADDR, cf, true, tmp_l1);
            (void)sfpu_gr_write_sumsq_half_r1(h0 + 5120u, TT_BM_L1_X_ACT_ADDR + 2560u, cf, true, tmp_l1);
        } else {
            float dsq[8];
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
                float cf[8]{};
                for (uint32_t r = 0u; r < ar; ++r) cf[r] = 2.0f * q38_sigmoid(0.25f * prev_inj[(g * 8u + r) * 4u + s]);
                for (uint32_t half = 0u; half < 2u; ++half) {
                    const uint32_t off = (g * 2u + half) * 40960u;
                    noc_read_sync(g_cfg.dram_coord[s], ttsim_hres_dram + off, TT_BM_L1_LEAD_HRES_ADDR, 40960u);
                    sfpu_gr_write_sumsq_half_r8(TT_BM_L1_LEAD_HRES_ADDR,
                                                TT_BM_L1_X_ACT_ADDR + g * TT_BM_X_GROUP_STRIDE + half * 20480u, cf,
                                                true, ar, tmp_l1, dsq);
                    noc_write_sync(g_cfg.dram_coord[s], ttsim_hres_dram + off, TT_BM_L1_LEAD_HRES_ADDR, 40960u);
                }
            }
        }
    }
}

} // namespace q38bm
