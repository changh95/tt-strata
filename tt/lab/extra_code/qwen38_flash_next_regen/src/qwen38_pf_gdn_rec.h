// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Ultra-Fast 96-Core Column-Multicast 3-TRISC GDN WY Recurrence (`src/qwen38_pf_gdn_rec.h`):
// - Pre-reads & batch-converts ALL `V` into L1 `v_f_all` (ZERO V unpack/cfg-switch inside chunk loop!)
// - Stores ALL `O` in L1 `o_all`, flushed via bulk 16 KB async writes AFTER recurrence!
// - `TT_MM_TRISC_GDN_REC` executes ALL 7 HiFi3 TF32 matmuls + Delta + S/S_rd at 1-cycle TTI speed on TRISC0/1/2
//   while `is_m_snd` BRISC concurrently prefetches & synchronizes chunk `ck+1`'s 57.4 KB WY packet!
#pragma once

#include "qwen38_pf_gdn_wy.h"

namespace q38pf {

// Configure Tensix ONCE for exact 2-phase HiFi2 `TT_MM_TRISC_GDN_REC` (TF32 SrcA/B, BF16 WY -> TF32, FP32 S_rd/Delta -> TF32!).
static inline void pf_gdn_bf16_rec_setup() {
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    g_brisc_tensix_dirty = true;
    const uint32_t bf16 = uint32_t(DataFormat::BF16), fp32 = uint32_t(DataFormat::FP32), tf32 = uint32_t(DataFormat::TF32);
    cfg(1u, (tf32 << 17) | (tf32 << 21) | (fp32 << 25) | (1u << 29));
    cfg(18u, 1u);
    cfg(68u, 0u);
    cfg(70u, 0x00000001u); // Default Pack = FP32 (TRISC2 switches to BF16 0x551 ONLY for O!)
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
    cfg(84u, 0x00400040u);
    cfg(92u, 0u);
    cfg(64u, (16u << 16) | 0x10u | bf16);
    cfg(72u, bf16);
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    cfg(112u, (512u << 16) | 0x10u | fp32);
    cfg(113u, 0x00000008u);
    cfg(120u, tf32);
    cfg(121u, 0x03u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 121u * 4u);
    FENCE();
    TTI_SETC16(5u, 4u);
    TTI_SETC16(15u, 0x0800u);
    TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(16u, 0x8080u);
    TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(19u, 0x8080u);
    TTI_SETC16(35u, 0x8000u);
    TTI_SETC16(37u, 0u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0820u);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 255u, 0u);
    TTI_SETADCXX(2u, 511u, 0u);
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

[[gnu::noinline]] static void pf_gdn_wy_recur(const PfLayerDesc &ld, uint32_t seq_len, uint32_t aux_base,
                                              bool reset_state) {
    const uint32_t w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t n_ck = seq_len >> 5, ck_per_ch = (n_ck + 7u) >> 3;
    const uint32_t strip_stride = seq_len * 32u;

    const uint32_t work_base = TT_PF_L1_ARENA_ADDR;           // s(0), ds(+2K), s_rd(+4K F32), del(+6K F32)
    const uint32_t s_l1 = work_base;                          // 8 KB: exact FP32 S[128][16]
    const uint32_t ds_l1 = work_base + 0x02000u;              // 8 KB: FP32 dS (also temp S read/write)
    const uint32_t s_rd_l1 = work_base + 0x04000u;            // 8 KB: 9b-TF32 FP32 copy of S
    const uint32_t sync_l1 = work_base + 0x07800u;            // 272 B: ready[4], flag[4], ack, fre[8]
    const uint32_t wy_stg[4] = {
        work_base + 0x08000u,                                 // 4 x 48 KB quad-buffered WY packets (47,168 B each)!
        work_base + 0x14000u,
        work_base + 0x20000u,
        work_base + 0x2C000u,
    };
    const uint32_t v_bf_all = work_base + 0x38000u;           // <= 128 KB: BF16 V[<=128][32][16] (ZERO conversion!)
    const uint32_t o_all = work_base + 0x58000u;              // <= 128 KB: BF16 O[<=128][32][16] (ends 0x78000!)

    const bool use_mcast = (g_cfg.grid_rows == 10u && g_cfg.grid_cols == 12u && nw == 120u);
    auto *rdy = (volatile uint32_t *)sync_l1;                 // +0..+60: 4 slots x 16 B
    auto *flg = (volatile uint32_t *)(sync_l1 + 64u);         // +64..+124: 4 slots x 16 B
    auto *ack = (volatile uint32_t *)(sync_l1 + 128u);        // +128: 16 B
    auto *fre = (volatile uint32_t *)(sync_l1 + 144u);        // +144..+268: 8 cores x 16 B
    if (use_mcast) {
        for (uint32_t i = 0u; i < 68u; ++i) rdy[i] = 0u;
        noc_mcast_setup(NOC1_BASE, g_cfg.cast_reserve);
        FENCE();
        pf_sync_chip();
    }

    const uint32_t r0 = use_mcast ? ((g_cfg.col + 5u) % 10u) : 0u;
    const uint32_t m_cb = use_mcast ? ((g_cfg.row + 10u - r0) % 10u) : 0u;
    const uint32_t loop_n = use_mcast ? ((m_cb < 8u) ? 1u : 0u) : ((w < 96u) ? ((95u - w) / nw + 1u) : 0u);
    if (loop_n > 0u) {
        if (!g_trisc_running) pf_trisc_hw_init_and_start();
    }

    for (uint32_t it = 0u; it < loop_n; ++it) {
        const uint32_t sl_idx = use_mcast ? (g_cfg.col * 8u + m_cb) : (w + it * nw);
        const uint32_t vh = sl_idx >> 3, cb = sl_idx & 7u;
        const bool is_m_snd = use_mcast && (cb == 0u);
        const bool is_m_rcv = use_mcast && (cb > 0u);
        const uint32_t v_strip = 64u + vh * 8u + cb, v_ch = v_strip & 7u;
        const uint32_t v_base = aux_base + kGdnQkvConvOff + (v_strip >> 3) * strip_stride;
        const uint32_t o_base = aux_base + kGdnOutOff + vh * seq_len * 32u;

        pf_gdn_bf16_rec_setup();
        const uint32_t s_i = trisc_issue(0u, TT_MM_TRISC_MOE_INIT, 0u | (63u << 8), 64u);
        trisc_wait(0u, s_i);

        const uint32_t n_ps = g_pack.active ? g_pack.n_segs : 1u;
        const uint32_t seg_n_ck = n_ck / n_ps;
        for (uint32_t ps = 0u; ps < n_ps; ++ps) {
            if (reset_state) {
                auto *sp = (uint32_t *)s_l1, *sr = (uint32_t *)s_rd_l1;
                for (uint32_t i = 0u; i < 2048u; ++i) { sp[i] = 0u; sr[i] = 0u; }
            } else {
                const uint32_t st_off = g_pack.active ? (g_pack.uslot[ps] * ld.state_slot_stride) : 0u;
                noc_read_sync(g_cfg.dram_noc0[cb], ld.state_addr + st_off + vh * 8192u, ds_l1, 8192u);
                const auto *dp = (const float *)ds_l1;
                auto *sp = (float *)s_l1, *sr = (float *)s_rd_l1;
                for (uint32_t k = 0u; k < 128u; ++k)
                    for (uint32_t v = 0u; v < 16u; ++v) {
                        const float x = dp[v * 128u + k];
                        sp[k * 16u + v] = x;
                        sr[k * 16u + v] = pf_round_tf32_9b(x);
                    }
            }
            FENCE_L1();
            const uint32_t ps_ck0 = ps * seg_n_ck, ps_ck1 = ps_ck0 + seg_n_ck;
            for (uint32_t ck0 = ps_ck0; ck0 < ps_ck1; ck0 += 128u) {
                const uint32_t sub_n = (ps_ck1 - ck0 < 128u) ? (ps_ck1 - ck0) : 128u;
            auto issue_wy = [&](uint32_t nck, uint32_t sl) {
                noc_read_chunked(g_cfg.dram_noc0[(vh + nck) & 7u],
                                 aux_base + kGdnWyOff + ((vh * ck_per_ch) + (nck >> 3)) * kGdnWyBlkBytes, wy_stg[sl],
                                 kGdnWyBlkBytes, sl, w & 3u);
            };
            auto mcast_wy = [&](uint32_t sl, uint32_t ready_val) {
                const uint32_t wy = wy_stg[sl];
                for (uint32_t off = 0u; off < kGdnWyBlkBytes; off += 16384u) {
                    const uint32_t rem = kGdnWyBlkBytes - off;
                    noc_mcast_send(NOC1_BASE, g_cfg.w_rect, wy + off, wy + off, rem < 16384u ? rem : 16384u);
                }
                flg[sl * 4u] = ready_val;
                FENCE_L1();
                noc_mcast_send(NOC1_BASE, g_cfg.w_rect, sync_l1 + 64u + sl * 16u, sync_l1 + sl * 16u, 16u);
            };
            if (!is_m_rcv) {
                issue_wy(ck0, 0u);
                if (sub_n > 1u) issue_wy(ck0 + 1u, 1u);
                if (sub_n > 2u) issue_wy(ck0 + 2u, 2u);
            }
            noc_read_chunked(g_cfg.dram_noc0[v_ch], v_base + ck0 * 1024u, v_bf_all, sub_n * 1024u, ID_AUX0, (w + 1u) & 3u);
            noc_wait_id(NOC0_BASE, ID_AUX0);
            FENCE();
            if (is_m_snd && sub_n > 0u) {
                noc_wait_id(NOC0_BASE, 0u);
                mcast_wy(0u, ck0 + 1u);
            }

            // 4-slot full pipeline: `TRISC0/1/2` computes `s0` || `is_m_snd` mcasts `s1` (47 KB!) || DRAM reads `s3`!
            for (uint32_t lc = 0u; lc < sub_n; ++lc) {
                const uint32_t ck = ck0 + lc, slot = lc & 3u;
                const uint32_t cur_wy = wy_stg[slot];
                if (!use_mcast) {
                    noc_wait_id(NOC0_BASE, slot);
                    if (lc + 3u < sub_n) issue_wy(ck + 3u, (lc + 3u) & 3u);
                } else if (is_m_rcv) {
                    while (rdy[slot * 4u] < ck + 1u) FENCE();
                }

                const uint32_t am1_u = *(const uint32_t *)cur_wy;
                const uint32_t o_ck = (o_all + lc * 1024u) | ((ck == 0u && it == 0u) ? 1u : 0u);
                const uint32_t v_ck = v_bf_all + lc * 1024u;
                const uint32_t s0 = trisc_issue(0u, TT_MM_TRISC_GDN_REC, cur_wy, v_ck, o_ck, work_base, am1_u);
                const uint32_t s1 = trisc_issue(1u, TT_MM_TRISC_GDN_REC, cur_wy, v_ck, o_ck, work_base, am1_u);
                const uint32_t s2 = trisc_issue(2u, TT_MM_TRISC_GDN_REC, cur_wy, v_ck, o_ck, work_base, am1_u);

                if (is_m_snd) {
                    if (lc + 1u < sub_n) {
                        const uint32_t ns = (lc + 1u) & 3u;
                        noc_wait_id(NOC0_BASE, ns);
                        mcast_wy(ns, ck + 2u);
                    }
                    if (lc + 3u < sub_n) {
                        if (lc >= 1u) {
                            for (uint32_t r = 1u; r < 8u; ++r)
                                while (fre[r * 4u] < ck) FENCE();
                        }
                        issue_wy(ck + 3u, (lc + 3u) & 3u);
                    }
                }
                trisc_wait(0u, s0);
                // TRISC0 finished reading `cur_wy` before Phase 4 S-update -> notify `is_m_snd` early!
                if (is_m_rcv) {
                    if (lc > 0u) noc_wait_id(NOC0_BASE, ID_UNI);
                    ack[0] = ck + 1u;
                    FENCE_L1();
                    noc_write_async_on(NOC0_BASE, g_cfg.w_sender, sync_l1 + 144u + cb * 16u, sync_l1 + 128u, 16u, ID_UNI,
                                       true, 0u);
                }
                trisc_wait(1u, s1);
                trisc_wait(2u, s2);
                FENCE();
            }
            if (is_m_rcv) noc_wait_id(NOC0_BASE, ID_UNI);
            noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[cb], o_base + ck0 * 1024u, o_all, sub_n * 1024u, ID_OUT_WR, w & 3u);
            if (is_m_snd) {
                for (uint32_t r = 1u; r < 8u; ++r) {
                    while (fre[r * 4u] < ck0 + sub_n) FENCE();
                }
                noc_wait_wr_sent(NOC1_BASE, ID_CAST);
            }
            noc_wait_id(NOC1_BASE, ID_OUT_WR);
            }
            const auto *sf_out = (const float *)s_l1;
            auto *ds_out = (float *)ds_l1;
            for (uint32_t v = 0u; v < 16u; ++v)
                for (uint32_t k = 0u; k < 128u; ++k)
                    ds_out[v * 128u + k] = sf_out[k * 16u + v];
            FENCE_L1();
            const uint32_t st_off = g_pack.active ? (g_pack.uslot[ps] * ld.state_slot_stride) : 0u;
            noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[cb], ld.state_addr + st_off + vh * 8192u, ds_l1, 8192u,
                                 ID_OUT_WR, w & 3u);
            noc_wait_id(NOC1_BASE, ID_OUT_WR);
        }
    }
    pf_sync_chip();
}

} // namespace q38pf
