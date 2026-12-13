// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Ultra-Fast 32-Lane SFPU Sequence-Sharded PLE Prefill (`src/qwen38_pf_ple.h`):
// - Stage 0: `trisc_mm` `key_proj` & `value_proj` on local `[T_loc, 2560]`
// - Stage 1: 16-row HW-transposed + 32-lane SFPU `RMSNorm(key) . RMSNorm(H_res) -> gate -> RMSNorm(val*gate)` (~18x faster!)
// - Stage 2: 9-token cross-chip boundary halo via `DRAM8-AG`
// - Stage 3: 16-token batched 32-lane SFPU dilation-3 4-tap conv1d + SiLU + `H_res` update (~40x faster!) + `ple.conv_hist_addr`!
#pragma once

#include "qwen38_pf_gr.h"

namespace q38pf {

constexpr uint32_t kPleGatedOff = 0x000000u;  // 4 x rpc x 5120 B (<= 2.62 MB/ch @ T=4096)
constexpr uint32_t kPleNormedOff = 0x300000u; // 4 x rpc x 5120 B (<= 2.62 MB/ch @ T=4096)
constexpr uint32_t kPleHaloOff = 0x600000u;   // 4 chips x 9 x 5120 B on ch 0..3 (184 KB/ch)

// Helper: 32-lane SFPU BF16 sum-of-squares over 40 blocks (2560 elems = 160 rows) in 3 chunks (`16+16+8`)!
static inline float pf_ple_sumsq_bf16_2560(uint32_t bf_l1, uint32_t tmp_sc) {
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);
    for (uint32_t b0 = 0u; b0 < 40u; b0 += 16u) {
        const uint32_t nb = (40u - b0 < 16u) ? (40u - b0) : 16u;
        pf_vec_unpack_bf16(bf_l1 + b0 * 128u, nb * 4u, 0u);
        for (uint32_t b = 0u; b < nb; ++b)
            for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, b * 4u + eo));
                TTI_SFPMAD(0u, 0u, eo ? 7u : 6u, eo ? 7u : 6u, 0u);
            }
    }
    return pf_vec_reduce_l67_scalar(tmp_sc);
}

[[gnu::noinline]] static void pf_run_ple_prefill(const PfPleDesc &ple, const PfScratchDesc &sc, uint32_t pos0,
                                                 uint32_t seq_len, uint32_t valid_len, bool reset_state,
                                                 bool use_alt_emb = false) {
    if (!ple.enabled || valid_len == 0u)
        return;
    const uint32_t nc = g_cfg.num_chips, w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t t_loc = seq_len / nc, sm = t_loc >> 6, rpc = (t_loc + 7u) >> 3, t_base = g_cfg.chip_idx * t_loc;
    const uint32_t ple_normed_off = ((4u * rpc * 5120u) + 0xFFFFu) & ~0xFFFFu;
    const uint32_t ple_halo_off = 2u * ple_normed_off;
    const uint32_t ple_emb_a = (use_alt_emb && sc.ple_emb_addr_alt != 0u) ? sc.ple_emb_addr_alt : sc.ple_emb_addr;

    // 1. Stage 0: `key_proj` (`[T_loc, 2560] x [2560, 10240]`) & `val_proj` (`[T_loc, 2560] x [2560, 2560]`)!
    pf_run_trisc_mm(sm, TT_Q38_DIM / 16u, 160u, 16u, TT_MM_FMT_BFP8, 1u, ple_emb_a, ple.key_mm_addr, sc.gr_up_addr,
                    1u, true, g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;
    pf_run_trisc_mm(sm, TT_Q38_DIM / 16u, 40u, 16u, TT_MM_FMT_BFP8, 1u, ple_emb_a, ple.val_mm_addr, sc.x_act_addr,
                    1u, true, g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;

    // 2. Stage 1: 16-row HW-transposed + 32-lane SFPU `gate -> gated -> normed` (`4 * sm * 4` tasks = 128 @ 2K, 256 @ 4K!)
    const uint32_t nk_l1 = TT_PF_L1_ARENA_ADDR;              // 4 x 5120 B = 20 KB
    const uint32_t nq_l1 = TT_PF_L1_ARENA_ADDR + 0x05000u;   // 20 KB
    const uint32_t nc_l1 = TT_PF_L1_ARENA_ADDR + 0x0A000u;   // 20 KB
    const uint32_t f_tmp = TT_PF_L1_ARENA_ADDR + 0x0F000u;   // 160 x 512 B = 80 KB (ends 0x023000)
    const uint32_t val_l1 = TT_PF_L1_ARENA_ADDR + 0x023000u; // 16 x 5120 B = 80 KB (ends 0x037000)
    const uint32_t key_l1 = TT_PF_L1_ARENA_ADDR + 0x037000u; // 16 x 5120 B = 80 KB (ends 0x04B000)
    const uint32_t hr_l1 = TT_PF_L1_ARENA_ADDR + 0x04B000u;  // 16 x 10240 B = 160 KB (ends 0x073000)
    const uint32_t out_g = TT_PF_L1_ARENA_ADDR + 0x073000u;  // 16 x 5120 B = 80 KB (ends 0x087000)
    const uint32_t out_n = TT_PF_L1_ARENA_ADDR + 0x087000u;  // 16 x 5120 B = 80 KB (ends 0x09B000)
    const uint32_t tmp_sc = TT_PF_L1_ARENA_ADDR + 0x09B000u; // 256 B scalar reduction scratch

    if (g_cfg.is_root) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            noc_read_sync(g_cfg.dram_noc0[s], ple.norm_key_addr, nk_l1 + s * 5120u, 5120u);
            noc_read_sync(g_cfg.dram_noc0[s], ple.norm_query_addr, nq_l1 + s * 5120u, 5120u);
            noc_read_sync(g_cfg.dram_noc0[s], ple.norm_conv_addr, nc_l1 + s * 5120u, 5120u);
        }
        mcast_all(nk_l1, nk_l1, 12u * 5120u);
    }
    pf_sync_chip();

    const uint32_t n_q16 = sm * 4u;
    for (uint32_t task = w; task < 4u * n_q16; task += nw) {
        const uint32_t s = task / n_q16, q16 = task - s * n_q16;
        const uint32_t lgm = q16 >> 2, q = q16 & 3u, r0 = q << 4, tl0 = (lgm << 6) + r0, lch = lgm & 7u;
        const uint32_t gm_40 = (lgm >> 3) * (40u * TT_MM_BF16_BLOCK_BYTES);
        const uint32_t gm_160 = (lgm >> 3) * (160u * TT_MM_BF16_BLOCK_BYTES);

        // Read `val` (160 x 512 B) -> HW transpose to `val_l1`!
        uint32_t infl = 0u;
        for (uint32_t f = 0u; f < 160u; ++f) {
            const uint32_t gn = f >> 2, fc = f & 3u;
            noc_read_async(g_cfg.dram_noc0[lch], sc.x_act_addr + gm_40 + gn * 8192u + (fc * 64u + r0) * 32u,
                           f_tmp + f * 512u, 512u, ID_AUX0, w & 3u);
            if (++infl == 8u) { noc_wait_id(NOC0_BASE, ID_AUX0); infl = 0u; }
        }
        noc_wait_id(NOC0_BASE, ID_AUX0);
        pf_hw_tr_setup(false);
        for (uint32_t f0 = 0u; f0 < 160u; f0 += 8u) {
            pf_hw_tr_block8(f_tmp + f0 * 512u, 512u, val_l1 + f0 * 32u, 5120u, 8u, 8u);
            pf_hw_tr_block8(f_tmp + f0 * 512u + 256u, 512u, val_l1 + 8u * 5120u + f0 * 32u, 5120u, 8u, 8u);
        }
        wait_tensix(WAIT_PACK);

        // Read `key[s]` (160 x 512 B) + face-tiled `H_res[s]` (160 x 1024 B -> interleave to `hr_l1[16][2560]`!)
        infl = 0u;
        for (uint32_t f = 0u; f < 160u; ++f) {
            const uint32_t gn = s * 40u + (f >> 2), fc = f & 3u;
            noc_read_async(g_cfg.dram_noc0[lch], sc.gr_up_addr + gm_160 + gn * 8192u + (fc * 64u + r0) * 32u,
                           f_tmp + f * 512u, 512u, ID_AUX0, w & 3u);
            if (++infl == 8u) { noc_wait_id(NOC0_BASE, ID_AUX0); infl = 0u; }
        }
        noc_wait_id(NOC0_BASE, ID_AUX0);
        for (uint32_t f0 = 0u; f0 < 160u; f0 += 8u) {
            pf_hw_tr_block8(f_tmp + f0 * 512u, 512u, key_l1 + f0 * 32u, 5120u, 8u, 8u);
            pf_hw_tr_block8(f_tmp + f0 * 512u + 256u, 512u, key_l1 + 8u * 5120u + f0 * 32u, 5120u, 8u, 8u);
        }
        wait_tensix(WAIT_PACK);
        // Read face-tiled BF16 `H_res[s]` (40 gn x 4 fc x 512 B) -> scatter to `hr_l1` (5120 B/row)!
        for (uint32_t gn = 0u; gn < 40u; ++gn) {
            const uint32_t h_blk = sc.hres_addr + pf_hres_blk_off(s, lgm, gn);
            for (uint32_t fc = 0u; fc < 4u; ++fc)
                noc_read_async(g_cfg.dram_noc0[lch], h_blk + fc * 2048u + r0 * 32u, f_tmp + fc * 512u, 512u, ID_AUX1,
                               (w + fc) & 3u);
            noc_wait_id(NOC0_BASE, ID_AUX1);
            for (uint32_t fc = 0u; fc < 4u; ++fc) {
                for (uint32_t r = 0u; r < 16u; ++r) {
                    const auto *sp = (const uint32_t *)(f_tmp + fc * 512u + r * 32u);
                    auto *dp = (uint32_t *)(hr_l1 + r * 5120u + (gn * 4u + fc) * 32u);
                    for (uint32_t u = 0u; u < 8u; ++u) dp[u] = sp[u];
                }
            }
        }
        FENCE_L1();

        const uint32_t nkw_a = nk_l1 + s * 5120u, nqw_a = nq_l1 + s * 5120u, ncw_a = nc_l1 + s * 5120u;
        pf_vec_setup(false);
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t gp_a = out_g + r * 5120u, np_a = out_n + r * 5120u;
            if (t_base + tl0 + r >= valid_len) {
                auto *gz = (uint32_t *)gp_a, *nz = (uint32_t *)np_a;
                for (uint32_t u = 0u; u < 1280u; ++u) { gz[u] = 0u; nz[u] = 0u; }
                continue;
            }
            const uint32_t kp_a = key_l1 + r * 5120u, vp_a = val_l1 + r * 5120u, hr_a = hr_l1 + r * 5120u;
            pf_vec_set_pack_fmt(false);
            const float ksq = pf_ple_sumsq_bf16_2560(kp_a, tmp_sc);
            const float qsq = pf_ple_sumsq_bf16_2560(hr_a, tmp_sc);
            const float ik = q38_rsqrtf(ksq * (1.0f / float(TT_Q38_DIM)) + 1e-6f);
            const float iq = q38_rsqrtf(qsq * (1.0f / float(TT_Q38_DIM)) + 1e-6f);
            // 32-lane SFPU fused `dot = sum(RMSNorm(key) * RMSNorm(H_res))`!
            TTI_SFPLOADI(6u, 0u, 0u);
            TTI_SFPLOADI(7u, 0u, 0u);
            pf_vec_load_imm(4u, ik);
            pf_vec_load_imm(5u, iq);
            for (uint32_t b0 = 0u; b0 < 40u; b0 += 16u) {
                const uint32_t nb = (40u - b0 < 16u) ? (40u - b0) : 16u;
                pf_vec_unpack_bf16(hr_a + b0 * 128u, nb * 4u, 0u);
                pf_vec_unpack_bf16_fast(kp_a + b0 * 128u, nb * 4u, 64u);
                pf_vec_unpack_bf16_fast(nkw_a + b0 * 128u, nb * 4u, 128u);
                pf_vec_unpack_bf16_fast(nqw_a + b0 * 128u, nb * 4u, 192u);
                for (uint32_t b = 0u; b < nb; ++b)
                    for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                        const uint32_t dr = b * 4u + eo;
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));        // hr
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 192u + dr)); // nqw
                        TTI_SFPADD(10u, 1u, 10u, 1u, 0u);
                        TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                        TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);                           // qn
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 64u + dr));  // key
                        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 128u + dr)); // nkw
                        TTI_SFPADD(10u, 3u, 10u, 3u, 0u);
                        TTI_SFPMUL(2u, 4u, 9u, 2u, 0u);
                        TTI_SFPMUL(2u, 3u, 9u, 2u, 0u);                           // kn
                        TTI_SFPMAD(0u, 2u, eo ? 7u : 6u, eo ? 7u : 6u, 0u);
                    }
            }
            const float dot = pf_vec_reduce_l67_scalar(tmp_sc) * 0.01976423537605237f;
            const float ad = (dot < 0.0f) ? -dot : dot;
            const float root = (ad > 1e-6f) ? (ad * q38_rsqrtf(ad)) : 1e-3f;
            const float g_in = (dot == 0.0f) ? 0.0f : ((dot < 0.0f) ? -root : root);
            const float gate = q38_sigmoid(g_in);
            // 32-lane SFPU `gated = val * gate` + `sumsq(gated)`!
            pf_vec_set_pack_fmt(true);
            TTI_SFPLOADI(6u, 0u, 0u);
            TTI_SFPLOADI(7u, 0u, 0u);
            pf_vec_load_imm(5u, gate);
            for (uint32_t b0 = 0u; b0 < 40u; b0 += 16u) {
                const uint32_t nb = (40u - b0 < 16u) ? (40u - b0) : 16u;
                pf_vec_unpack_bf16(vp_a + b0 * 128u, nb * 4u, 0u, (b0 > 0u) ? WAIT_PACK : 0u);
                for (uint32_t b = 0u; b < nb; ++b)
                    for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                        const uint32_t dr = b * 4u + eo;
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
                        TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
                        TTI_SFPMAD(0u, 0u, eo ? 7u : 6u, eo ? 7u : 6u, 0u);
                    }
                pf_vec_pack(0u, nb, gp_a + b0 * 128u);
            }
            wait_tensix(WAIT_PACK);
            pf_vec_set_pack_fmt(false);
            const float ig = q38_rsqrtf(pf_vec_reduce_l67_scalar(tmp_sc) * (1.0f / float(TT_Q38_DIM)) + 1e-6f);
            // 32-lane SFPU `normed = gated * ig * (1 + ncw)`!
            pf_vec_set_pack_fmt(true);
            pf_vec_load_imm(5u, ig);
            for (uint32_t b0 = 0u; b0 < 40u; b0 += 16u) {
                const uint32_t nb = (40u - b0 < 16u) ? (40u - b0) : 16u;
                pf_vec_unpack_bf16(gp_a + b0 * 128u, nb * 4u, 0u, (b0 > 0u) ? WAIT_PACK : 0u);
                pf_vec_unpack_bf16_fast(ncw_a + b0 * 128u, nb * 4u, 64u);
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
                pf_vec_pack(0u, nb, np_a + b0 * 128u);
            }
            wait_tensix(WAIT_PACK);
        }
        FENCE();
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t tl = tl0 + r, off = (s * rpc + (tl >> 3)) * 5120u;
            noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[tl & 7u], sc.aux_work_addr + kPleGatedOff + off,
                               out_g + r * 5120u, 5120u, ID_OUT_WR, true, (w + r) & 3u);
            noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[tl & 7u], sc.aux_work_addr + ple_normed_off + off,
                               out_n + r * 5120u, 5120u, ID_OUT_WR, true, (w + r) & 3u);
            if ((r & 3u) == 3u) noc_wait_id(NOC1_BASE, ID_OUT_WR);
        }
    }
    pf_sync_chip();

    // 3. Stage 2: Exchange last 9 `normed` tokens per chip via `DRAM8-AG`!
    constexpr uint32_t kHaloChB = 46080u;
    const uint32_t halo_base = sc.aux_work_addr + ple_halo_off;
    if (g_cfg.is_root) {
        const uint32_t hbuf = TT_PF_L1_ARENA_ADDR;
        for (uint32_t s = 0u; s < 4u; ++s) {
            for (uint32_t k = 0u; k < 9u; ++k) {
                const uint32_t tl = (t_loc >= 9u) ? (t_loc - 9u + k) : 0u;
                if (t_base + tl < valid_len && t_loc >= 9u) {
                    noc_read_sync(g_cfg.dram_noc0[tl & 7u],
                                  sc.aux_work_addr + ple_normed_off + (s * rpc + (tl >> 3)) * 5120u, hbuf + k * 5120u,
                                  5120u);
                } else {
                    auto *zp = (uint32_t *)(hbuf + k * 5120u);
                    for (uint32_t u = 0u; u < 1280u; ++u) zp[u] = 0u;
                }
            }
            FENCE_L1();
            noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[s], halo_base + g_cfg.chip_idx * kHaloChB, hbuf, kHaloChB,
                                 ID_OUT_WR, 0u);
            noc_wait_id(NOC1_BASE, ID_OUT_WR);
        }
    }
    pf_sync_chip();
    if (nc > 1u)
        pf_eth_dram8_sync(halo_base + g_cfg.chip_idx * kHaloChB, halo_base, kHaloChB, false);

    // 4. Stage 3: 16-token batched 32-lane SFPU causal dilation-3 conv1d + SiLU + H_res update (`160` tasks)!
    const uint32_t c_per_seg = g_pack.active ? (nc / g_pack.n_segs) : nc;
    const uint32_t seg_u = g_pack.active ? (g_cfg.chip_idx / c_per_seg) : 0u;
    const bool seg_first_c = !g_pack.active ? (g_cfg.chip_idx == 0u) : ((g_cfg.chip_idx % c_per_seg) == 0u);
    const bool seg_last_c =
        !g_pack.active ? (g_cfg.chip_idx == (valid_len - 1u) / t_loc) : ((g_cfg.chip_idx % c_per_seg) == c_per_seg - 1u);
    const uint32_t seg_hist_addr = ple.conv_hist_addr + (g_pack.active ? g_pack.uslot[seg_u] * 46080u : 0u);

    const uint32_t cw_l1 = TT_PF_L1_ARENA_ADDR;             // 80 KB
    const uint32_t ih_l1 = TT_PF_L1_ARENA_ADDR + 0x14000u;  // 180 KB
    const uint32_t n_buf = TT_PF_L1_ARENA_ADDR + 0x44000u;  // 25 x 128 B = 3200 B (9 hist + 16 new BF16!)
    const uint32_t g_buf = TT_PF_L1_ARENA_ADDR + 0x45000u;  // 16 x 128 B = 2048 B BF16
    const uint32_t h_buf = TT_PF_L1_ARENA_ADDR + 0x46000u;  // 16 x 256 B = 4096 B FP32
    const uint32_t cw_b = TT_PF_L1_ARENA_ADDR + 0x47000u;   // 4 x 128 B = 512 B BF16 (4 taps x 64 dims!)
    if (g_cfg.is_root) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            noc_read_sync(g_cfg.dram_noc0[s], ple.conv_w_addr, cw_l1 + s * 20480u, 20480u);
            if (!seg_first_c) {
                noc_read_sync(g_cfg.dram_noc0[s], halo_base + (g_cfg.chip_idx - 1u) * kHaloChB, ih_l1 + s * kHaloChB,
                              kHaloChB);
            } else if (!reset_state) {
                noc_read_sync(g_cfg.dram_noc0[s], seg_hist_addr, ih_l1 + s * kHaloChB, kHaloChB);
            } else {
                auto *zp = (uint32_t *)(ih_l1 + s * kHaloChB);
                for (uint32_t u = 0u; u < kHaloChB / 4u; ++u) zp[u] = 0u;
            }
        }
        mcast_all(cw_l1, cw_l1, 81920u);
        mcast_all(ih_l1, ih_l1, 4u * kHaloChB);
    }
    pf_sync_chip();

    pf_vec_setup(true);
    pf_sfpu_record_sigmoid_replay();
    for (uint32_t task = w; task < 160u; task += nw) {
        const uint32_t s = task / 40u, b = task - s * 40u, d0 = b * 64u;
        // Copy 4 taps x 64 BF16 -> unpack ONCE into Dst[128..143] (`128..131=w0, 132..135=w1, 136..139=w2, 140..143=w3`)!
        const auto *cwb = (const uint16_t *)(cw_l1 + s * 20480u);
        auto *cwd = (uint16_t *)cw_b;
        for (uint32_t tp = 0u; tp < 4u; ++tp)
            for (uint32_t i = 0u; i < 64u; ++i)
                cwd[tp * 64u + i] = cwb[tp * TT_Q38_DIM + d0 + i];
        // Initialize linear history `n_buf[0..8]` in exact chronological order (`pos0 + t_base - 9 .. -1`)!
        const auto *ihb = (const uint16_t *)(ih_l1 + s * kHaloChB);
        auto *nb_p = (uint16_t *)n_buf;
        for (uint32_t k = 0u; k < 9u; ++k) {
            const uint32_t src_sl = seg_first_c ? ((pos0 + k) % 9u) : k;
            for (uint32_t i = 0u; i < 64u; ++i)
                nb_p[k * 64u + i] = ihb[src_sl * TT_Q38_DIM + d0 + i];
        }
        FENCE_L1();
        pf_vec_unpack_bf16(cw_b, 16u, 128u);

        const uint32_t h_fc_tmp = TT_PF_L1_ARENA_ADDR + 0x48000u; // 4 x 512 B = 2 KB face-tiled BF16 H_res staging!
        const uint32_t loc_valid = (valid_len > t_base) ? ((valid_len - t_base < t_loc) ? (valid_len - t_base) : t_loc) : 0u;
        for (uint32_t tl0 = 0u; tl0 < loc_valid; tl0 += 16u) {
            const uint32_t nt = (loc_valid - tl0 < 16u) ? (loc_valid - tl0) : 16u;
            const uint32_t nt_bytes = ((nt + 1u) & ~1u) * 32u; // 64B-multiple GDDR6 transfer!
            const uint32_t lgm = tl0 >> 6, r0 = tl0 & 63u, lch = lgm & 7u;
            const uint32_t h_blk = sc.hres_addr + pf_hres_blk_off(s, lgm, b);
            for (uint32_t fc = 0u; fc < 4u; ++fc)
                noc_read_async(g_cfg.dram_noc0[lch], h_blk + fc * 2048u + r0 * 32u, h_fc_tmp + fc * 512u, nt_bytes,
                               ID_AUX1, fc);
            for (uint32_t r = 0u; r < nt; ++r) {
                const uint32_t tl = tl0 + r;
                const uint32_t off5 = (s * rpc + (tl >> 3)) * 5120u + d0 * 2u;
                noc_read_async(g_cfg.dram_noc0[tl & 7u], sc.aux_work_addr + kPleGatedOff + off5, g_buf + r * 128u,
                               128u, ID_AUX0, 0u);
                noc_read_async(g_cfg.dram_noc0[tl & 7u], sc.aux_work_addr + ple_normed_off + off5,
                               n_buf + (9u + r) * 128u, 128u, ID_AUX0, 1u);
                if ((r & 3u) == 3u || r + 1u == nt) noc_wait_id(NOC0_BASE, ID_AUX0);
            }
            noc_wait_id(NOC0_BASE, ID_AUX1);
            for (uint32_t r = 0u; r < nt; ++r)
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    const auto *sp = (const uint32_t *)(h_fc_tmp + fc * 512u + r * 32u);
                    auto *dp = (uint32_t *)(h_buf + r * 128u + fc * 32u);
                    for (uint32_t u = 0u; u < 8u; ++u) dp[u] = sp[u];
                }
            FENCE_L1();
            // 32-lane SFPU 4-tap dilation-3 conv1d + SiLU + gated + BF16 H_res for ALL `nt <= 16` tokens!
            pf_vec_unpack_bf16(n_buf + 0u * 128u, 64u, 0u);  // t - 9
            pf_vec_unpack_bf16_fast(n_buf + 3u * 128u, 64u, 64u); // t - 6
            for (uint32_t bl = 0u; bl < nt; ++bl)
                for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                    const uint32_t dr = bl * 4u + eo;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 128u + eo));
                    TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + dr));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 132u + eo));
                    TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
                }
            pf_vec_unpack_bf16_fast(n_buf + 6u * 128u, 64u, 64u); // t - 3
            for (uint32_t bl = 0u; bl < nt; ++bl)
                for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                    const uint32_t dr = bl * 4u + eo;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + dr));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 136u + eo));
                    TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
                }
            pf_vec_unpack_bf16_fast(n_buf + 9u * 128u, 64u, 64u); // t - 0
            for (uint32_t bl = 0u; bl < nt; ++bl)
                for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                    const uint32_t dr = bl * 4u + eo;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + dr));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 140u + eo));
                    TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
                    pf_sfpu_silu_replayed();
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
                }
            pf_vec_unpack_bf16_fast(g_buf, 64u, 64u); // + gated
            for (uint32_t bl = 0u; bl < nt; ++bl)
                for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                    const uint32_t dr = bl * 4u + eo;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + dr));
                    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
                }
            pf_vec_unpack_bf16_fast(h_buf, 64u, 64u); // + H_res (BF16)
            for (uint32_t bl = 0u; bl < nt; ++bl)
                for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                    const uint32_t dr = bl * 4u + eo;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + dr));
                    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
                }
            pf_vec_pack(0u, nt, h_buf);
            wait_tensix(WAIT_PACK);
            FENCE();
            for (uint32_t r = 0u; r < nt; ++r)
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    const auto *sp = (const uint32_t *)(h_buf + r * 128u + fc * 32u);
                    auto *dp = (uint32_t *)(h_fc_tmp + fc * 512u + r * 32u);
                    for (uint32_t u = 0u; u < 8u; ++u) dp[u] = sp[u];
                }
            FENCE_L1();
            for (uint32_t fc = 0u; fc < 4u; ++fc)
                noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[lch], h_blk + fc * 2048u + r0 * 32u,
                                   h_fc_tmp + fc * 512u, nt_bytes, ID_OUT_WR, true, (w + fc) & 3u);
            noc_wait_id(NOC1_BASE, ID_OUT_WR);
            // Shift last 9 rows `n_buf[nt .. nt+8]` -> `n_buf[0..8]`!
            auto *nu = (uint32_t *)n_buf;
            for (uint32_t k = 0u; k < 9u; ++k)
                for (uint32_t u = 0u; u < 32u; ++u)
                    nu[k * 32u + u] = nu[(nt + k) * 32u + u];
        }
        // Write final 9-slot circular ring directly into Track 1/2 `ple.conv_hist_addr` from `seg_last_c`!
        if (seg_last_c) {
            const uint32_t end_pos = g_pack.active ? (pos0 + g_pack.seg_len) : (pos0 + valid_len);
            for (uint32_t k = 0u; k < 9u; ++k) {
                const uint32_t sl = (end_pos + k) % 9u;
                const auto *sp = (const uint32_t *)(n_buf + k * 128u);
                auto *dp = (uint32_t *)(g_buf + sl * 128u);
                for (uint32_t u = 0u; u < 32u; ++u) dp[u] = sp[u];
            }
            FENCE_L1();
            for (uint32_t sl = 0u; sl < 9u; ++sl)
                noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[s], seg_hist_addr + sl * 5120u + d0 * 2u,
                                   g_buf + sl * 128u, 128u, ID_OUT_WR, true, w & 3u);
            noc_wait_id(NOC1_BASE, ID_OUT_WR);
        }
    }
    pf_sync_chip();
    if (nc > 1u) {
        if (g_cfg.is_root && seg_last_c) {
            const uint32_t hbuf = TT_PF_L1_ARENA_ADDR;
            for (uint32_t s = 0u; s < 4u; ++s) {
                noc_read_sync(g_cfg.dram_noc0[s], seg_hist_addr, hbuf, kHaloChB);
                noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[s], halo_base + g_cfg.chip_idx * kHaloChB, hbuf,
                                     kHaloChB, ID_OUT_WR, 0u);
                noc_wait_id(NOC1_BASE, ID_OUT_WR);
            }
        }
        pf_sync_chip();
        pf_eth_dram8_sync(halo_base + g_cfg.chip_idx * kHaloChB, halo_base, kHaloChB, false);
        if (g_cfg.is_root) {
            const uint32_t hbuf = TT_PF_L1_ARENA_ADDR;
            const uint32_t n_u = g_pack.active ? g_pack.n_segs : 1u;
            for (uint32_t u = 0u; u < n_u; ++u) {
                const uint32_t lc = g_pack.active ? ((u + 1u) * c_per_seg - 1u) : ((valid_len - 1u) / t_loc);
                if (g_cfg.chip_idx == lc) continue;
                const uint32_t dst_h = ple.conv_hist_addr + (g_pack.active ? g_pack.uslot[u] * 46080u : 0u);
                for (uint32_t s = 0u; s < 4u; ++s) {
                    noc_read_sync(g_cfg.dram_noc0[s], halo_base + lc * kHaloChB, hbuf, kHaloChB);
                    noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[s], dst_h, hbuf, kHaloChB, ID_OUT_WR, 0u);
                    noc_wait_id(NOC1_BASE, ID_OUT_WR);
                }
            }
        }
        pf_sync_chip();
    }
}

} // namespace q38pf
