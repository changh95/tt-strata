// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full GDN Linear Attention prefill layer (`src/qwen38_pf_gdn.h`):
// 1. `trisc_mm` fused `in_proj` (`[T, 2560] x [2560, 4160]`, 65 N-blocks BFP8) -> `proj_out_addr`
// 2. Parallel 160-strip causal `conv1d + SiLU` (writing exact `[3][16]` FP32 `conv_hist` into `ld.aux_state_addr`!)
//    + `g/beta` prep (masking `t >= valid_len` with `g=0, beta=0`) + L2-norm `Q/K` (`q_scale = 1/sqrt(128)`)
// 3. Chunked WY (`C=32`) prep + 96-core HiFi3 TF32 FPU recurrence (writing exact FP32 `S` into `ld.state_addr`!)
// 4. Parallel plain RMSNorm(`O`, `norm_w`) * `sigmoid(Z)` -> `sub_in_addr` -> `trisc_mm` `out_proj` + `DRAM8-RS`!
#pragma once

#include "qwen38_pf_gdn_rec.h"

namespace q38pf {

static inline uint32_t pf_xact_a_mode(uint32_t seq_len) {
    return (g_cfg.num_chips == 4u && (((seq_len >> 2) >> 6) & 7u) != 0u) ? 4u : 0u;
}

// Phase 2: Parallel 3-segment time-split 160-strip causal `conv1d + SiLU` (reads BFP8 or BF16 `proj_out`!) + `g/beta` + `Q/K` L2!
[[gnu::noinline]] static void pf_gdn_conv_gb_qk(const PfLayerDesc &ld, const PfScratchDesc &sc, uint32_t seq_len,
                                                uint32_t valid_len, bool reset_state, bool proj_bfp8 = false) {
    const uint32_t w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t m_blocks = seq_len >> 6;
    const uint32_t n_ck = seq_len >> 5;
    const uint32_t strip_stride = seq_len * 32u;
    const uint32_t p_blk_b = proj_bfp8 ? 4352u : TT_MM_BF16_BLOCK_BYTES;
    const uint32_t p_gm_stride = proj_bfp8 ? (64u * 4352u + TT_MM_BF16_BLOCK_BYTES) : (65u * TT_MM_BF16_BLOCK_BYTES);

    const uint32_t p0_l1 = TT_PF_L1_ARENA_ADDR;              // 384 B: A_log[12] + dt_bias[12] + norm_w[128]
    const uint32_t cw_l1 = TT_PF_L1_ARENA_ADDR + 0x00400u;   // 128 B: 16 x 4 BF16 conv weights
    const uint32_t cw_dup = TT_PF_L1_ARENA_ADDR + 0x00500u;  // 4 x 256 B = 1024 B: 4-row dup F32 weights -> Dst[128..143]!
    const uint32_t hist_l1 = TT_PF_L1_ARENA_ADDR + 0x00C00u; // 192 B: [3][16] FP32 conv_hist
    const uint32_t bf8_in = TT_PF_L1_ARENA_ADDR + 0x01000u;  // 4 x 1152 B = 4.6 KB quad-buffered BFP8 face read-ahead!
    const uint32_t out_l1 = TT_PF_L1_ARENA_ADDR + 0x02400u;  // 2 x 2048 B double-buffered conv_out!
    const uint32_t seg_bf = TT_PF_L1_ARENA_ADDR + 0x18000u;  // Contiguous [1 pad + 3 hist + n_blk*64][16 BF16] (<= 132 KB!)

    if (g_cfg.is_root) {
        noc_read_sync(g_cfg.dram_noc0[0], ld.param0_addr, p0_l1, 384u);
        mcast_all(p0_l1, p0_l1, 384u);
    }
    pf_sync_chip();

    // 2a. 3-segment time-split (or n_segs packed user-split!) contiguous-buffer 4-tap conv1d + SiLU!
    const uint32_t n_seg = g_pack.active ? g_pack.n_segs : ((m_blocks >= 6u && nw >= 60u) ? 3u : 1u);
    const uint32_t n_conv_tasks = 160u * n_seg;
    const uint32_t last_vgm = (valid_len > 0u) ? ((valid_len - 1u) >> 6) : 0u;
    pf_vec_setup(true);
    pf_sfpu_record_sigmoid_replay();
    auto issue_proj_face = [&](uint32_t gm, uint32_t gn, uint32_t fc, uint32_t dst_l1, uint32_t id) {
        const uint32_t blk_addr = sc.proj_out_addr + (gm >> 3) * p_gm_stride + gn * p_blk_b;
        const uint32_t ch = gm & 7u;
        if (proj_bfp8) {
            noc_read_async(g_cfg.dram_noc0[ch], blk_addr + fc * 64u, dst_l1, 64u, id, w & 3u);
            noc_read_async(g_cfg.dram_noc0[ch], blk_addr + 256u + fc * 1024u, dst_l1 + 64u, 1024u, id, (w + 1u) & 3u);
        } else {
            noc_read_async(g_cfg.dram_noc0[ch], blk_addr + fc * 2048u, dst_l1, 2048u, id, w & 3u);
        }
    };
    for (uint32_t tk = w; tk < n_conv_tasks; tk += nw) {
        const uint32_t seg = tk / 160u, s = tk - seg * 160u;
        const uint32_t gm_lo = (m_blocks * seg) / n_seg, gm_hi = (m_blocks * (seg + 1u)) / n_seg;
        const uint32_t n_blk = gm_hi - gm_lo;
        const uint32_t ch = s & 7u, slot = s >> 3, gn = s >> 2, fc = s & 3u;
        const uint32_t dst_base = sc.aux_work_addr + kGdnQkvConvOff + slot * strip_stride;
        const bool seg_has_valid = ((gm_lo << 6) < valid_len);

        noc_read_async(g_cfg.dram_noc0[ch], ld.gdn_conv_w_addr + slot * 128u, cw_l1, 128u, ID_AUX0, w & 3u);
        if ((seg == 0u || g_pack.active) && !reset_state) {
            const uint32_t aux_off = g_pack.active ? (g_pack.uslot[seg] * ld.aux_slot_stride) : 0u;
            noc_read_async(g_cfg.dram_noc0[ch], ld.aux_state_addr + aux_off + slot * 192u, hist_l1, 192u, ID_AUX0, w & 3u);
        }
        noc_wait_id(NOC0_BASE, ID_AUX0);
        const auto *cwb = (const uint16_t *)cw_l1;
        auto *cwd = (float *)cw_dup;
        for (uint32_t k = 0u; k < 4u; ++k)
            for (uint32_t l = 0u; l < 16u; ++l) {
                const float wv = q38_bf16_to_f32(cwb[l * 4u + k]);
                for (uint32_t r = 0u; r < 4u; ++r) cwd[k * 64u + r * 16u + l] = wv;
            }
        FENCE_L1();

        if (!seg_has_valid) {
            auto *op = (uint32_t *)out_l1;
            for (uint32_t i = 0u; i < 512u; ++i) op[i] = 0u;
            FENCE_L1();
            for (uint32_t gm = gm_lo; gm < gm_hi; ++gm) {
                noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[ch], dst_base + gm * 2048u, out_l1, 2048u, ID_OUT_WR,
                                   true, w & 3u);
                if (((gm - gm_lo) & 7u) == 7u) noc_wait_id(NOC1_BASE, ID_OUT_WR);
            }
            noc_wait_id(NOC1_BASE, ID_OUT_WR);
            continue;
        }

        // Pass A: Read all `n_blk` blocks (+ `gm_lo - 1` for solo seg > 0) into contiguous `seg_bf + 128u`
        const bool need_prev = (!g_pack.active) && (seg > 0u);
        const uint32_t rd_lo = need_prev ? (gm_lo - 1u) : gm_lo;
        const uint32_t n_rd = gm_hi - rd_lo;
        if (proj_bfp8) {
            pf_vec_set_unpack_bfp8_4t();
            const uint32_t b_off = (w * 3u) % n_rd; // Break 120-core 1-channel DRAM bank convoy!
            auto rd_idx = [&](uint32_t k) { return (b_off + k < n_rd) ? (b_off + k) : (b_off + k - n_rd); };
            for (uint32_t pf = 0u; pf < 4u && pf < n_rd; ++pf)
                issue_proj_face(rd_lo + rd_idx(pf), gn, fc, bf8_in + pf * 1152u, pf);
            for (uint32_t k = 0u; k < n_rd; ++k) {
                const uint32_t bi = rd_idx(k), qsl = k & 3u, cur_bf8 = bf8_in + qsl * 1152u;
                noc_wait_id(NOC0_BASE, qsl);
                const uint32_t dst_bf = (need_prev && bi == 0u) ? out_l1 : (seg_bf + 128u + (rd_lo + bi - gm_lo) * 2048u);
                if (k >= 2u) TTI_STALLWAIT(STALL_MATH, WAIT_PACK);
                pf_vec_unpack_bfp8_face(cur_bf8, 0u, (k & 1u) * 64u);
                TTI_STALLWAIT(STALL_PACK, WAIT_FPU);
                pf_vec_pack((k & 1u) * 64u, 16u, dst_bf);
                if (k + 4u < n_rd) {
                    wait_tensix(WAIT_UNPACK0);
                    issue_proj_face(rd_lo + rd_idx(k + 4u), gn, fc, cur_bf8, qsl);
                }
            }
            wait_tensix(WAIT_PACK);
            FENCE();
        } else {
            for (uint32_t bi = 0u; bi < n_rd; ++bi) {
                const uint32_t dst_bf = (need_prev && bi == 0u) ? out_l1 : (seg_bf + 128u + (rd_lo + bi - gm_lo) * 2048u);
                issue_proj_face(rd_lo + bi, gn, fc, dst_bf, 0u);
            }
            noc_wait_id(NOC0_BASE, 0u);
            FENCE();
        }

        auto *hbf = (uint16_t *)(seg_bf + 32u);
        const auto *hf = (const float *)hist_l1;
        if (need_prev) {
            const auto *prev3 = (const uint32_t *)(out_l1 + 61u * 32u);
            auto *hd = (uint32_t *)(seg_bf + 32u);
            for (uint32_t i = 0u; i < 24u; ++i) hd[i] = prev3[i];
        } else {
            for (uint32_t t = 0u; t < 3u; ++t)
                for (uint32_t l = 0u; l < 16u; ++l)
                    hbf[t * 16u + l] = reset_state ? 0u : q38_f32_to_bf16(hf[t * 16u + l]);
        }
        FENCE_L1();

        // Pass B: Zero-DRAM-wait, zero-pack-stall ping-pong (`Dst[0..63]` / `Dst[192..255]`) 4-tap conv1d + SiLU!
        pf_vec_restore_f32_unpack();
        pf_vec_unpack_f32(cw_dup, 4u, 128u); // Dst[128..143] = w0..w3!
        wait_tensix(WAIT_UNPACK0);
        bool bf16_armed = false;
        uint32_t final_h_off = 32u;
        bool prev_packed = false;
        uint32_t prev_gm = 0u, prev_nr = 0u, prev_out = 0u, prev_wid = ID_OUT_WR, prev_rb = 0u;
        auto flush_prev_conv = [&]() {
            if (!prev_packed) return;
            wait_tensix(WAIT_PACK);
            FENCE();
            if (prev_gm == gm_lo && !need_prev && !reset_state) {
                const auto *rb = (const uint16_t *)(prev_rb + 128u);
                auto *op = (uint16_t *)prev_out;
                const uint32_t r_fix = (prev_nr < 3u) ? prev_nr : 3u;
                for (uint32_t r = 0u; r < r_fix; ++r)
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        float acc = 0.0f;
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const uint32_t idx = r + k;
                            const float x = (idx < 3u) ? hf[idx * 16u + l] : q38_bf16_to_f32(rb[(idx - 3u) * 16u + l]);
                            acc += x * q38_bf16_to_f32(cwb[l * 4u + k]);
                        }
                        op[r * 16u + l] = q38_f32_to_bf16(acc * q38_sigmoid(acc));
                    }
            }
            if (prev_nr < 64u) {
                auto *op = (uint16_t *)prev_out;
                for (uint32_t i = prev_nr * 16u; i < 64u * 16u; ++i) op[i] = 0u;
            }
            FENCE_L1();
            noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[ch], dst_base + prev_gm * 2048u, prev_out, 2048u, prev_wid,
                               true, w & 3u);
            prev_packed = false;
        };
        for (uint32_t bi = 0u; bi < n_blk; ++bi) {
            const uint32_t gm = gm_lo + bi, sl = bi & 1u, da = sl ? 192u : 0u;
            const uint32_t cur_rb = seg_bf + bi * 2048u, cur_out = out_l1 + sl * 2048u;
            const uint32_t wr_id = sl ? ID_OUT_WR : (ID_OUT_WR - 1u);
            const uint32_t t0 = gm << 6;
            const uint32_t nr = (t0 < valid_len) ? ((valid_len - t0 < 64u) ? (valid_len - t0) : 64u) : 0u;
            if (nr > 0u) {
                if (!bf16_armed) { pf_vec_unpack_bf16(cur_rb + 32u, 64u, da); bf16_armed = true; }
                else pf_vec_unpack_bf16_fast(cur_rb + 32u, 64u, da);
                pf_vec_unpack_bf16_fast(cur_rb + 64u, 64u, 64u);
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                TTI_SFPLOAD(4u, 3u, 0u, 128u);
                TTI_SFPLOAD(5u, 3u, 0u, 130u);
                TTI_SFPLOAD(6u, 3u, 0u, 132u);
                TTI_SFPLOAD(7u, 3u, 0u, 134u);
                if (da == 0u) {
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        TTI_SFPLOAD(0u, 3u, 0u, 0u);  TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 64u); TTI_SFPMAD(1u, 6u, 0u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 0u);
                        TTI_SFPLOAD(0u, 3u, 0u, 2u);  TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 66u); TTI_SFPMAD(1u, 7u, 0u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 2u);
                        TTI_INCRWC(0u, 4u, 0u, 0u);
                    }
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    pf_vec_unpack_bf16_fast(cur_rb + 96u, 64u, 64u);
                    TTI_SFPLOAD(4u, 3u, 0u, 136u); TTI_SFPLOAD(5u, 3u, 0u, 138u);
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        TTI_SFPLOAD(0u, 3u, 0u, 0u);  TTI_SFPLOAD(1u, 3u, 0u, 64u); TTI_SFPMAD(1u, 4u, 0u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 0u);
                        TTI_SFPLOAD(0u, 3u, 0u, 2u);  TTI_SFPLOAD(1u, 3u, 0u, 66u); TTI_SFPMAD(1u, 5u, 0u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 2u);
                        TTI_INCRWC(0u, 4u, 0u, 0u);
                    }
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    pf_vec_unpack_bf16_fast(cur_rb + 128u, 64u, 64u);
                    TTI_SFPLOAD(6u, 3u, 0u, 140u);
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        TTI_SFPLOAD(0u, 3u, 0u, 0u); TTI_SFPLOAD(1u, 3u, 0u, 64u); TTI_SFPMAD(1u, 6u, 0u, 0u, 0u);
                        pf_sfpu_silu_replayed(); TTI_SFPSTORE(0u, 3u, 0u, 0u); TTI_INCRWC(0u, 4u, 0u, 0u);
                    }
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    TTI_SFPLOAD(6u, 3u, 0u, 142u);
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        TTI_SFPLOAD(0u, 3u, 0u, 2u); TTI_SFPLOAD(1u, 3u, 0u, 66u); TTI_SFPMAD(1u, 6u, 0u, 0u, 0u);
                        pf_sfpu_silu_replayed(); TTI_SFPSTORE(0u, 3u, 0u, 2u); TTI_INCRWC(0u, 4u, 0u, 0u);
                    }
                } else {
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        TTI_SFPLOAD(0u, 3u, 0u, 192u); TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 64u);  TTI_SFPMAD(1u, 6u, 0u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 192u);
                        TTI_SFPLOAD(0u, 3u, 0u, 194u); TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 66u);  TTI_SFPMAD(1u, 7u, 0u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 194u);
                        TTI_INCRWC(0u, 4u, 0u, 0u);
                    }
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    pf_vec_unpack_bf16_fast(cur_rb + 96u, 64u, 64u);
                    TTI_SFPLOAD(4u, 3u, 0u, 136u); TTI_SFPLOAD(5u, 3u, 0u, 138u);
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        TTI_SFPLOAD(0u, 3u, 0u, 192u); TTI_SFPLOAD(1u, 3u, 0u, 64u); TTI_SFPMAD(1u, 4u, 0u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 192u);
                        TTI_SFPLOAD(0u, 3u, 0u, 194u); TTI_SFPLOAD(1u, 3u, 0u, 66u); TTI_SFPMAD(1u, 5u, 0u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 194u);
                        TTI_INCRWC(0u, 4u, 0u, 0u);
                    }
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    pf_vec_unpack_bf16_fast(cur_rb + 128u, 64u, 64u);
                    TTI_SFPLOAD(6u, 3u, 0u, 140u);
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        TTI_SFPLOAD(0u, 3u, 0u, 192u); TTI_SFPLOAD(1u, 3u, 0u, 64u); TTI_SFPMAD(1u, 6u, 0u, 0u, 0u);
                        pf_sfpu_silu_replayed(); TTI_SFPSTORE(0u, 3u, 0u, 192u); TTI_INCRWC(0u, 4u, 0u, 0u);
                    }
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    TTI_SFPLOAD(6u, 3u, 0u, 142u);
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        TTI_SFPLOAD(0u, 3u, 0u, 194u); TTI_SFPLOAD(1u, 3u, 0u, 66u); TTI_SFPMAD(1u, 6u, 0u, 0u, 0u);
                        pf_sfpu_silu_replayed(); TTI_SFPSTORE(0u, 3u, 0u, 194u); TTI_INCRWC(0u, 4u, 0u, 0u);
                    }
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                flush_prev_conv(); // Previous block's pack ALREADY finished under this block's 4-tap conv+SiLU!
                if (bi >= 2u) noc_wait_id(NOC1_BASE, wr_id);
                pf_vec_pack(da, 16u, cur_out);
                prev_packed = true; prev_gm = gm; prev_nr = nr; prev_out = cur_out; prev_wid = wr_id; prev_rb = cur_rb;
                const uint32_t seg_last_vgm = g_pack.active ? (gm_hi - 1u) : last_vgm;
                if (gm == seg_last_vgm) final_h_off = bi * 2048u + (nr + 1u) * 32u;
            } else {
                flush_prev_conv();
                if (bi >= 2u) noc_wait_id(NOC1_BASE, wr_id);
                auto *op = (uint32_t *)cur_out;
                for (uint32_t i = 0u; i < 512u; ++i) op[i] = 0u;
                FENCE_L1();
                noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[ch], dst_base + gm * 2048u, cur_out, 2048u, wr_id, true,
                                   w & 3u);
            }
        }
        flush_prev_conv();
        noc_wait_id(NOC1_BASE, ID_OUT_WR);
        noc_wait_id(NOC1_BASE, ID_OUT_WR - 1u);
        const uint32_t seg_last_vgm = g_pack.active ? (gm_hi - 1u) : last_vgm;
        if (seg_last_vgm >= gm_lo && seg_last_vgm < gm_hi) {
            const auto *final_h = (const uint16_t *)(seg_bf + final_h_off);
            auto *ho = (float *)hist_l1;
            for (uint32_t i = 0u; i < 48u; ++i) ho[i] = q38_bf16_to_f32(final_h[i]);
            FENCE_L1();
            const uint32_t aux_off = g_pack.active ? (g_pack.uslot[seg] * ld.aux_slot_stride) : 0u;
            noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[ch], ld.aux_state_addr + aux_off + slot * 192u, hist_l1, 192u,
                               ID_OUT_WR, true, w & 3u);
            noc_wait_id(NOC1_BASE, ID_OUT_WR);
        }
    }

    // 2b. 100% 32-lane SFPU `g[vh][t] = -exp(A_log)*softplus(a+dt_bias)` & `beta[vh][t] = sigmoid(b)` (ZERO scalar exp/log!)
    const auto *al = (const float *)p0_l1;
    const auto *db = (const float *)(p0_l1 + 48u);
    const uint32_t ab_l1 = TT_PF_L1_ARENA_ADDR + 0x04000u;   // 4096 B: face 0 (a) + face 1 (b) exact BF16
    const uint32_t bsig_l1 = TT_PF_L1_ARENA_ADDR + 0x05000u; // 4096 B: FP32 sigmoid(b)
    const uint32_t gb_out = TT_PF_L1_ARENA_ADDR + 0x06000u;  // 12 x 512 B = 6144 B
    const uint32_t db_dup = TT_PF_L1_ARENA_ADDR + 0x07800u;  // 512 B: 4-row dup db[16] + neg_exp_al[16]
    const uint32_t ag_l1 = TT_PF_L1_ARENA_ADDR + 0x08000u;   // 4096 B: FP32 g = -exp(A_log)*softplus(a+db)
    if (w < m_blocks) {
        auto *dp = (float *)db_dup;
        for (uint32_t l = 0u; l < 16u; ++l) {
            const float dv = (l < 12u) ? db[l] : 0.0f;
            const float nv = (l < 12u) ? -q38_expf(al[l]) : 0.0f;
            for (uint32_t r = 0u; r < 4u; ++r) {
                dp[r * 16u + l] = dv;
                dp[64u + r * 16u + l] = nv;
            }
        }
        FENCE_L1();
        pf_vec_set_pack_fmt(false);
        pf_vec_restore_f32_unpack();
        pf_vec_unpack_f32(db_dup, 2u, 128u); // Dst[128..131]=db, Dst[132..135]=neg_exp_al!
        wait_tensix(WAIT_UNPACK0);
        // Exact FP32-poly `exp(L0 <= 0) -> L2` in REPLAY(0, 27) (100% pure TTI_*, bit-exact FP32!).
        TTI_REPLAY(0u, 27u, 0u, 1u);
        TTI_SFPMOV(0u, 0u, 1u, 0u);
        TTI_SFPADDI(0x42AEu, 1u, 0u);
        TTI_SFPMOV(0u, 9u, 2u, 2u);
        TTI_SFPENCC(3u, 0u, 0u, 10u);
        TTI_SFPIADD(4095u, 1u, 1u, 9u);
        TTI_SFPMUL(0u, 13u, 9u, 1u, 0u);
        TTI_SFPLOADI(3u, 0u, 19264u);
        TTI_SFPADDI(19264u, 1u, 0u);
        TTI_SFPADD(10u, 1u, 3u, 3u, 2u);
        TTI_SFPMUL(3u, 14u, 9u, 3u, 0u);
        TTI_SFPADD(10u, 0u, 3u, 0u, 2u);
        TTI_SFPLOADI(4u, 8u, 0x3C08u); TTI_SFPLOADI(4u, 10u, 0x8889u);
        TTI_SFPLOADI(5u, 8u, 0x3D2Au); TTI_SFPLOADI(5u, 10u, 0xAAABu);
        TTI_SFPMAD(4u, 0u, 5u, 4u, 0u);
        TTI_SFPLOADI(5u, 8u, 0x3E2Au); TTI_SFPLOADI(5u, 10u, 0xAAABu);
        TTI_SFPMAD(4u, 0u, 5u, 4u, 0u);
        TTI_SFPLOADI(5u, 0u, 16128u);
        TTI_SFPMAD(4u, 0u, 5u, 4u, 0u);
        TTI_SFPMAD(4u, 0u, 10u, 4u, 0u);
        TTI_SFPMAD(4u, 0u, 10u, 0u, 0u);
        TTI_SFPIADD(127u, 1u, 1u, 5u);
        TTI_SFPSETEXP(0u, 9u, 1u, 0u);
        TTI_SFPMUL(1u, 0u, 9u, 2u, 0u);
        TTI_SFPENCC(0u, 0u, 0u, 10u);
    }
    bool gb_sfpu_armed = false;
    for (uint32_t gm = w; gm < m_blocks; gm += nw) {
        const uint32_t base = sc.proj_out_addr + (gm >> 3) * p_gm_stride + 64u * p_blk_b;
        noc_read_sync(g_cfg.dram_noc0[gm & 7u], base, ab_l1, 4096u);
        if (!gb_sfpu_armed) {
            pf_vec_unpack_bf16(ab_l1, 64u, 0u);
            gb_sfpu_armed = true;
        } else {
            pf_vec_unpack_bf16_fast(ab_l1, 64u, 0u);
        }
        pf_vec_unpack_bf16_fast(ab_l1 + 2048u, 64u, 64u);
        auto sfpu_exp_neg_fp32 = []() { TTI_REPLAY(0u, 27u, 0u, 0u); };
        auto sfpu_sig_fp32 = [&]() {
            TTI_SFPMOV(0u, 0u, 7u, 0u);
            TTI_SFPSETSGN(1u, 0u, 0u, 1u);
            sfpu_exp_neg_fp32();
            TTI_SFPADD(10u, 2u, 10u, 0u, 0u);
            TTI_SFPARECIP(0u, 0u, 1u, 0u);
            TTI_SFPLOADI(3u, 0u, 16384u);
            TTI_SFPMAD(0u, 1u, 3u, 0u, 1u);
            TTI_SFPMUL(1u, 0u, 9u, 0u, 0u);
            TTI_SFPENCC(3u, 0u, 0u, 10u);
            TTI_SFPSETCC(0u, 7u, 0u, 0u);
            TTI_SFPMUL(2u, 0u, 9u, 0u, 0u);
            TTI_SFPENCC(0u, 0u, 0u, 10u);
        };
        // Pass 1: exact FP32 32-lane SFPU `sigmoid(b)` -> Dst[64..127] -> bsig_l1!
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t b = 0u; b < 16u; ++b) {
            TTI_SFPLOAD(0u, 3u, 0u, 64u); sfpu_sig_fp32(); TTI_SFPSTORE(0u, 3u, 0u, 64u);
            TTI_SFPLOAD(0u, 3u, 0u, 66u); sfpu_sig_fp32(); TTI_SFPSTORE(0u, 3u, 0u, 66u);
            TTI_INCRWC(0u, 4u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        pf_vec_pack(64u, 16u, bsig_l1);
        // Pass 2: exact FP32 32-lane SFPU `softplus(a+db) = max(x,0) + log(1+exp(-|x|))` (`< 3.5e-5` max err!)
        auto sfpu_sp_half = [&](uint32_t eo) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, 128u + eo)); // db (survives exp_neg!)
            for (uint32_t b = 0u; b < 16u; ++b) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, eo));
                TTI_SFPADD(10u, 0u, 6u, 0u, 0u); // x = a + db
                TTI_SFPMOV(0u, 0u, 7u, 0u);
                TTI_SFPENCC(3u, 0u, 0u, 10u);
                TTI_SFPSETCC(0u, 7u, 0u, 0u);
                TTI_SFPMOV(0u, 9u, 7u, 0u);      // L7 = max(x, 0) (survives exp_neg!)
                TTI_SFPENCC(0u, 0u, 0u, 10u);
                TTI_SFPSETSGN(1u, 0u, 0u, 1u);   // L0 = -|x|
                sfpu_exp_neg_fp32();
                TTI_SFPMOV(0u, 2u, 0u, 0u);      // L0 = t = exp(-|x|) in [0, 1]
                pf_sfpu_load_imm_u32(4u, 0x3D268EE3u); // +0.0406634 (c5)
                pf_sfpu_load_imm_u32(5u, 0xBE1FC5C1u); // -0.1560295 (c4)
                TTI_SFPMAD(4u, 0u, 5u, 4u, 0u);
                pf_sfpu_load_imm_u32(5u, 0x3E9C5D2Fu); // +0.3054000 (c3)
                TTI_SFPMAD(4u, 0u, 5u, 4u, 0u);
                pf_sfpu_load_imm_u32(5u, 0xBEFE5B6Du); // -0.4967887 (c2)
                TTI_SFPMAD(4u, 0u, 5u, 4u, 0u);
                TTI_SFPMAD(4u, 0u, 10u, 4u, 0u); // *t + 1.0
                TTI_SFPMAD(4u, 0u, 7u, 0u, 0u);  // t*P(t) + max(x, 0) = softplus(x)
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, eo));
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        };
        sfpu_sp_half(0u);
        sfpu_sp_half(2u);
        TTI_SFPLOAD(6u, 3u, 0u, 132u);
        TTI_SFPLOAD(7u, 3u, 0u, 134u);
        for (uint32_t b = 0u; b < 16u; ++b) {
            TTI_SFPLOAD(0u, 3u, 0u, 0u); TTI_SFPMUL(0u, 6u, 9u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 0u);
            TTI_SFPLOAD(0u, 3u, 0u, 2u); TTI_SFPMUL(0u, 7u, 9u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 2u);
            TTI_INCRWC(0u, 4u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        pf_vec_pack(0u, 16u, ag_l1);
        wait_tensix(WAIT_PACK);
        FENCE();
        const auto *agf = (const uint32_t *)ag_l1;
        const auto *bsf = (const uint32_t *)bsig_l1;
        const uint32_t t0 = gm << 6;
        const uint32_t vr = (t0 < valid_len) ? ((valid_len - t0 < 64u) ? (valid_len - t0) : 64u) : 0u;
        for (uint32_t vh = 0u; vh < 12u; ++vh) {
            auto *go = (uint32_t *)(gb_out + vh * 512u);
            for (uint32_t r = 0u; r < vr; ++r) {
                go[r * 2u + 0u] = agf[r * 16u + vh];
                go[r * 2u + 1u] = bsf[r * 16u + vh];
            }
            for (uint32_t r = vr; r < 64u; ++r) {
                go[r * 2u + 0u] = 0u;
                go[r * 2u + 1u] = 0u;
            }
        }
        FENCE_L1();
        for (uint32_t vh = 0u; vh < 12u; ++vh) {
            noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[vh & 7u],
                               sc.aux_work_addr + kGdnGbOff + ((vh >> 3) * n_ck + gm * 2u) * 256u, gb_out + vh * 512u,
                               512u, ID_OUT_WR, true, (w + vh) & 3u);
        }
        noc_wait_id(NOC1_BASE, ID_OUT_WR);
    }
    pf_sync_chip();
}

// Phase 4: 32-lane SFPU Plain RMSNorm(`O`, `norm_w`) * `sigmoid(Z)` -> BFP8 or BF16 `sub_in_addr`!
[[gnu::noinline]] static void pf_gdn_gated_norm(const PfLayerDesc &ld, const PfScratchDesc &sc, uint32_t seq_len,
                                                bool proj_bfp8 = false, bool sub_bfp8 = false) {
    const uint32_t w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t m_blocks = seq_len >> 6;
    const uint32_t n_tasks = m_blocks * 12u;
    const uint32_t z_blk_b = proj_bfp8 ? 4352u : TT_MM_BF16_BLOCK_BYTES;
    const uint32_t o_blk_b = sub_bfp8 ? 4352u : TT_MM_BF16_BLOCK_BYTES;

    const uint32_t p0_l1 = TT_PF_L1_ARENA_ADDR;              // 384 B (norm_w @ +96)
    const uint32_t nw_f_l1 = TT_PF_L1_ARENA_ADDR + 0x00400u; // 8 slices x 256 B = 2 KB (4-row dup norm_w!)
    const uint32_t o_l1 = TT_PF_L1_ARENA_ADDR + 0x01000u;    // 2 x 16 KB double-buffered!
    const uint32_t z_l1 = TT_PF_L1_ARENA_ADDR + 0x09000u;    // 2 x 16 KB double-buffered!
    const uint32_t ir_l1 = TT_PF_L1_ARENA_ADDR + 0x11000u;   // 64 rows x 64 B = 4 KB: per-row `inv_rms` broadcast!
    const uint32_t out_l1 = TT_PF_L1_ARENA_ADDR + 0x12000u;  // 2 x 16 KB double-buffered!

    if (g_cfg.is_root) {
        noc_read_sync(g_cfg.dram_noc0[0], ld.param0_addr, p0_l1, 384u);
        mcast_all(p0_l1, p0_l1, 384u);
    }
    pf_sync_chip();
    const auto *nwb = (const uint16_t *)(p0_l1 + 96u);
    auto *nwd = (float *)nw_f_l1;
    for (uint32_t cb = 0u; cb < 8u; ++cb) {
        for (uint32_t l = 0u; l < 16u; ++l) {
            const float v = q38_bf16_to_f32(nwb[cb * 16u + l]);
            for (uint32_t r = 0u; r < 4u; ++r)
                nwd[cb * 64u + r * 16u + l] = v;
        }
    }
    FENCE_L1();

    pf_vec_setup(true);
    // Record 11-insn `SFPLUTFP32` sigmoid (slots 0..10) + 9-insn sumsq MAD (slots 11..19) ONCE!
    TTI_REPLAY(0u, 11u, 0u, 1u);
    TTI_SFPLOAD(3u, 3u, 0u, 0u); pf_sfpu_sigmoid_lut_l3(); TTI_SFPSTORE(3u, 3u, 0u, 0u);
    TTI_SFPLOAD(3u, 3u, 0u, 2u); pf_sfpu_sigmoid_lut_l3(); TTI_SFPSTORE(3u, 3u, 0u, 2u);
    TTI_INCRWC(0u, 4u, 0u, 0u);
    TTI_REPLAY(11u, 9u, 0u, 1u);
    TTI_SFPLOAD(0u, 3u, 0u, 64u); TTI_SFPLOAD(1u, 3u, 0u, 0u); TTI_SFPMAD(0u, 0u, 1u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(0u, 3u, 0u, 66u); TTI_SFPLOAD(1u, 3u, 0u, 2u); TTI_SFPMAD(0u, 0u, 1u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 2u);
    TTI_INCRWC(0u, 4u, 0u, 0u);
    pf_vec_unpack_f32(nw_f_l1, 8u, 320u); // Dst[320..351] = norm_w[cb][16] (persists across ALL tasks!)
    wait_tensix(WAIT_UNPACK0);

    const uint32_t z_gm_stride = proj_bfp8 ? (64u * 4352u + TT_MM_BF16_BLOCK_BYTES) : (65u * TT_MM_BF16_BLOCK_BYTES);
    auto issue_oz = [&](uint32_t tk, uint32_t sl) {
        const uint32_t gm = tk / 12u, vh = tk - gm * 12u, ch = gm & 7u;
        const uint32_t id = sl ? ID_AUX1 : ID_AUX0;
        const uint32_t o_base = sc.aux_work_addr + kGdnOutOff + vh * seq_len * 32u + gm * 2048u;
        for (uint32_t cb = 0u; cb < 8u; ++cb)
            noc_read_async(g_cfg.dram_noc0[cb], o_base, o_l1 + sl * 16384u + cb * 2048u, 2048u, id, cb & 3u);
        const uint32_t z_src = sc.proj_out_addr + (gm >> 3) * z_gm_stride + (40u + vh * 2u) * z_blk_b;
        noc_read_chunked(g_cfg.dram_noc0[ch], z_src, z_l1 + sl * 16384u, 2u * z_blk_b, id, w & 3u);
    };
    if (w < n_tasks) issue_oz(w, 0u);
    uint32_t wr_idx = 0u;
    for (uint32_t task = w; task < n_tasks; task += nw) {
        const uint32_t gm = task / 12u, vh = task - gm * 12u;
        const uint32_t ch = gm & 7u, o_sl = wr_idx & 1u;
        const uint32_t cur_o = o_l1 + o_sl * 16384u, cur_z = z_l1 + o_sl * 16384u;
        const uint32_t cur_out = out_l1 + o_sl * 16384u;
        const uint32_t wr_id = o_sl ? ID_OUT_WR : (ID_OUT_WR - 1u);
        if (task + nw < n_tasks) issue_oz(task + nw, o_sl ^ 1u);
        noc_wait_id(NOC0_BASE, o_sl ? ID_AUX1 : ID_AUX0);

        pf_vec_set_pack_fmt(false);
        pf_vec_set_unpack_bf16_64();
        for (uint32_t cb = 0u; cb < 8u; ++cb) {
            pf_vec_unpack_bf16_fast(cur_o + cb * 2048u, 64u, cb == 0u ? 0u : 64u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            if (cb == 0u) {
                for (uint32_t b = 0u; b < 16u; ++b) {
                    TTI_SFPLOAD(0u, 3u, 0u, 0u); TTI_SFPMUL(0u, 0u, 9u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 0u);
                    TTI_SFPLOAD(0u, 3u, 0u, 2u); TTI_SFPMUL(0u, 0u, 9u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 2u);
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                }
            } else {
                for (uint32_t b = 0u; b < 16u; ++b) TTI_REPLAY(11u, 9u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t b = 0u; b < 16u; ++b) {
            TTI_SFPLOAD(0u, 3u, 0u, 0u); TTI_SFPLOAD(1u, 3u, 0u, 2u);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u); pf_vec_hreduce8_lreg0();
            TTI_SFPSTORE(0u, 3u, 0u, 0u);
            TTI_INCRWC(0u, 4u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        pf_vec_pack(0u, 16u, ir_l1);
        wait_tensix(WAIT_PACK);
        FENCE();
        auto *irp = (float *)ir_l1;
        for (uint32_t r = 0u; r < 64u; ++r) {
            const float ir = q38_rsqrtf(irp[r * 16u] * (1.0f / 128.0f) + 1e-6f);
            float *row = irp + r * 16u;
            row[0] = row[1] = row[2] = row[3] = row[4] = row[5] = row[6] = row[7] = ir;
            row[8] = row[9] = row[10] = row[11] = row[12] = row[13] = row[14] = row[15] = ir;
        }
        FENCE_L1();
        if (wr_idx >= 2u) noc_wait_id(NOC1_BASE, wr_id);

        // Unpack `ir_l1` -> Dst[256..319], then process 4 faces at a time (2 blocks) via 1-cycle TTI_INCRWC!
        if (sub_bfp8) pf_vec_set_pack_bfp8_16t();
        else pf_vec_set_pack_fmt(true);
        pf_vec_restore_f32_unpack();
        pf_vec_unpack_f32(ir_l1, 16u, 256u);
        wait_tensix(WAIT_UNPACK0);
        auto gn_face = [](uint32_t fc, uint32_t cb) {
            const uint32_t fb = fc * 64u;
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, 320u + cb * 4u));      // norm_w cols 0..7
            tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, 320u + cb * 4u + 2u)); // norm_w cols 8..15
            for (uint32_t b = 0u; b < 16u; ++b) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, fb));
                TTI_SFPLOAD(1u, 3u, 0u, 384u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                TTI_SFPLOAD(1u, 3u, 0u, 256u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, fb));
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, fb + 2u));
                TTI_SFPLOAD(1u, 3u, 0u, 386u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                TTI_SFPLOAD(1u, 3u, 0u, 258u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                TTI_SFPMUL(0u, 7u, 9u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, fb + 2u));
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        };
        if (!proj_bfp8) pf_vec_set_unpack_bf16_64();
        for (uint32_t blk = 0u; blk < 2u; ++blk) {
            if (proj_bfp8) {
                pf_vec_set_unpack_bfp8_16t();
                for (uint32_t fc = 0u; fc < 4u; ++fc)
                    pf_vec_unpack_bfp8_face(cur_z + blk * 4352u, fc, fc * 64u);
                pf_vec_set_unpack_bf16_64();
            } else {
                for (uint32_t fc = 0u; fc < 4u; ++fc)
                    pf_vec_unpack_bf16_fast(cur_z + blk * 8192u + fc * 2048u, 64u, fc * 64u);
            }
            // Pass 1: 3-cycle `SFPLUTFP32(3, 6)` sigmoid(Z) across all 4 faces (`Dst[0..255]`) in ONE contiguous sweep!
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            pf_sfpu_load_sigmoid_lut();
            for (uint32_t b = 0u; b < 64u; ++b) TTI_REPLAY(0u, 11u, 0u, 0u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            for (uint32_t fc = 0u; fc < 4u; ++fc) {
                const uint32_t cb = blk * 4u + fc;
                pf_vec_unpack_bf16_fast(cur_o + cb * 2048u, 64u, 384u);
                gn_face(fc, cb);
            }
            if (sub_bfp8) pf_vec_pack_bfp8_4faces(0u, cur_out + blk * 4352u);
            else pf_vec_pack(0u, 64u, cur_out + blk * 8192u);
            wait_tensix(WAIT_PACK);
        }
        FENCE();
        const uint32_t sub_dst = sc.sub_in_addr + ((gm >> 3) * 24u + vh * 2u) * o_blk_b;
        noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[ch], sub_dst, cur_out, 2u * o_blk_b, wr_id, w & 3u);
        ++wr_idx;
    }
    noc_wait_id(NOC1_BASE, ID_OUT_WR);
    noc_wait_id(NOC1_BASE, ID_OUT_WR - 1u);
    if (sub_bfp8) cfg(68u, 0u);
    pf_sync_chip();
}

inline uint32_t g_gq_sub[11]{}; // [0..5]=gdn(proj,conv,prep,rec,norm,out_rs), [6..10]=qsa(proj,prep,idx,flash,out_rs)

// Full GDN layer: `in_proj (o_bfp8!) -> 3-seg conv1d+gb+qk -> WY prep -> 96-core WY recur -> gated norm (BFP8!) -> out_proj (a_bfp8!) + RS`.
[[maybe_unused, gnu::noinline]] static void pf_run_gdn_layer(const PfLayerDesc &ld, const PfScratchDesc &sc, uint32_t seq_len,
                                               uint32_t valid_len, bool reset_state, bool do_rs = true,
                                               bool a_bfp8 = false, bool o_bfp8 = false,
                                               uint32_t *async_rs_seq = nullptr, bool proj_bfp8 = true) {
    const uint32_t m_blocks = seq_len >> 6;
    const uint32_t a_mode = pf_xact_a_mode(seq_len) | (a_bfp8 ? 8u : 0u);
    const bool sub_bfp8 = true;
    const uint32_t t0 = wall_clock_lo();
    pf_run_trisc_mm(m_blocks, TT_Q38_DIM / 16u, 65u, 16u, TT_MM_FMT_BFP8, 1u, sc.x_act_addr, ld.proj_mm_addr,
                    sc.proj_out_addr, 1u | a_mode | (proj_bfp8 ? (16u | 64u) : 0u), true, g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;
    const uint32_t t1 = wall_clock_lo();
    pf_gdn_conv_gb_qk(ld, sc, seq_len, valid_len, reset_state, proj_bfp8);
    const uint32_t t2 = wall_clock_lo();
    pf_gdn_wy_prep(seq_len, sc.aux_work_addr);
    const uint32_t t3 = wall_clock_lo();
    pf_gdn_wy_recur(ld, seq_len, sc.aux_work_addr, reset_state);
    const uint32_t t4 = wall_clock_lo();
    pf_gdn_gated_norm(ld, sc, seq_len, proj_bfp8, sub_bfp8);
    const uint32_t t5 = wall_clock_lo();
    const uint32_t out_mode = ((g_cfg.num_chips == 4u && do_rs) ? 2u : 1u) | (sub_bfp8 ? 8u : 0u) | (o_bfp8 ? 16u : 0u);
    pf_run_trisc_mm(m_blocks, TT_Q38_GDN_V_DIM / 16u, 40u, 16u, TT_MM_FMT_BFP8, 1u, sc.sub_in_addr, ld.out_mm_addr,
                    sc.rs_src_addr, out_mode, true, g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;
    if (g_cfg.num_chips == 4u && do_rs) {
        const uint32_t sm = m_blocks >> 2, ch_slots = (sm + 7u) >> 3;
        const uint32_t rs_b = ch_slots * 40u * (o_bfp8 ? 4352u : TT_MM_BF16_BLOCK_BYTES);
        if (async_rs_seq != nullptr) *async_rs_seq = pf_eth_dram8_start(sc.rs_src_addr, sc.rs_dst_addr, rs_b, true);
        else pf_eth_dram8_sync(sc.rs_src_addr, sc.rs_dst_addr, rs_b, true);
    }
    if (g_cfg.is_root) {
        g_gq_sub[0] += t1 - t0; g_gq_sub[1] += t2 - t1; g_gq_sub[2] += t3 - t2;
        g_gq_sub[3] += t4 - t3; g_gq_sub[4] += t5 - t4; g_gq_sub[5] += wall_clock_lo() - t5;
    }
}

} // namespace q38pf
