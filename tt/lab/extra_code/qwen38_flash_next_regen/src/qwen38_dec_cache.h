// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Parallel 120-Core On-Device `TT_DEC_OP_CACHE_COPY` for Track 1 (`brisc_qwen38_decode.cpp`):
// - Flushes/loads Track 1 L1-resident GDN state, transposed conv1d history, QSA tails, and PLE history
// - Copies 36L FP32 GDN + conv + 12L/13L QSA tail + PLE hist + CoW 128-tok KV & idx_k pages (< 1.5 ms @ 32K!)
#pragma once

#include "qwen38_cache_fw.h"
#include "qwen38_dec_head.h"

namespace q38dec {

[[gnu::noinline, gnu::optimize("Os")]] static void dec_sync_l1_gdn_conv(const DecLayerDesc *layers, uint32_t max_l,
                                                                        bool to_dram, uint32_t wr_noc) {
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t max_c = (159u / nh) + 1u;
    uint32_t infl = 0u;
    for (uint32_t l = 0u; l < max_l; ++l) {
        const DecLayerDesc &ld = layers[l];
        if (ld.is_qsa || ld.state_addr == 0u) continue;
        const uint32_t first_gs = ld.sub_idx * TT_Q38_GDN_SLICES;
        for (uint32_t sl = 0u; sl < TT_Q38_GDN_SLICES; ++sl) {
            const uint32_t gs = first_gs + sl;
            if ((gs % nh) != h) continue;
            const uint32_t l1_slot = gs / nh;
            if (l1_slot < 31u) {
                const uint32_t vh = sl >> 3, cb = sl & 7u;
                const uint32_t l1_a = TT_DEC_L1_GDN_STATE_ADDR + l1_slot * 8192u;
                const uint32_t dr_a = ld.state_addr + vh * 8192u;
                if (to_dram) {
                    noc_write_async_on(wr_noc, g_cfg.dram_coord[cb], dr_a, l1_a, 8192u, 6u);
                    if (++infl == 8u) { noc_wait_id(wr_noc, 6u); infl = 0u; }
                } else {
                    noc_read_async(g_cfg.dram_coord[cb], dr_a, l1_a, 8192u, 10u);
                    if (++infl == 8u) { noc_wait_id(NOC0_BASE, 10u); infl = 0u; }
                }
            }
        }
        if (ld.aux_state_addr != 0u) {
            if (to_dram) { noc_wait_id(wr_noc, 6u); } else { noc_wait_id(NOC0_BASE, 10u); }
            infl = 0u;
            for (uint32_t i = 0u; h + i * nh < 160u; ++i) {
                const uint32_t c_idx = ld.sub_idx * max_c + i;
                if (c_idx >= 85u) continue;
                const uint32_t s = h + i * nh;
                const uint32_t tmp = TT_DEC_L1_SCRATCH_ADDR;
                const uint32_t l1_c = TT_DEC_L1_GDN_CONV_ADDR + c_idx * 192u;
                const uint32_t dr_c = ld.aux_state_addr + (s >> 3) * 192u;
                if (to_dram) {
                    // Transpose Track 1 [16 ch][3 taps] -> DRAM [3 taps][16 ch]!
                    const auto *src = (const float *)l1_c;
                    auto *dst = (float *)tmp;
                    for (uint32_t ch_i = 0u; ch_i < 16u; ++ch_i) {
                        dst[0u * 16u + ch_i] = src[ch_i * 3u + 0u];
                        dst[1u * 16u + ch_i] = src[ch_i * 3u + 1u];
                        dst[2u * 16u + ch_i] = src[ch_i * 3u + 2u];
                    }
                    FENCE_L1();
                    noc_write_async_on(wr_noc, g_cfg.dram_coord[s & 7u], dr_c, tmp, 192u, 6u);
                    noc_wait_id(wr_noc, 6u);
                } else {
                    noc_read_sync(g_cfg.dram_coord[s & 7u], dr_c, tmp, 192u);
                    const auto *src = (const float *)tmp;
                    auto *dst = (float *)l1_c;
                    for (uint32_t ch_i = 0u; ch_i < 16u; ++ch_i) {
                        dst[ch_i * 3u + 0u] = src[0u * 16u + ch_i];
                        dst[ch_i * 3u + 1u] = src[1u * 16u + ch_i];
                        dst[ch_i * 3u + 2u] = src[2u * 16u + ch_i];
                    }
                    FENCE();
                }
            }
        }
    }
    if (to_dram) { noc_wait_id(wr_noc, 6u); } else { noc_wait_id(NOC0_BASE, 10u); }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_sync_l1_leads(const DecLayerDesc *layers, const DecPleDesc &ple,
                                                                     uint32_t max_l, bool to_dram, uint32_t wr_noc) {
    if (ple.enabled && ple.conv_hist_addr != 0u) {
        if (g_cfg.num_leads >= 4u) {
            if (g_cfg.core_idx < 4u) {
                if (to_dram) {
                    noc_write_async_on(wr_noc, g_cfg.dram_coord[g_cfg.core_idx], ple.conv_hist_addr,
                                       TT_DEC_L1_EXTRA_ADDR, 46080u, 6u);
                    noc_wait_id(wr_noc, 6u);
                } else {
                    noc_read_sync(g_cfg.dram_coord[g_cfg.core_idx], ple.conv_hist_addr, TT_DEC_L1_EXTRA_ADDR, 46080u);
                }
            }
        } else if (g_cfg.core_idx == 0u) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (to_dram) {
                    noc_write_async_on(wr_noc, g_cfg.dram_coord[s], ple.conv_hist_addr,
                                       TT_DEC_L1_EXTRA_ADDR + s * 46080u, 46080u, 6u);
                    noc_wait_id(wr_noc, 6u);
                } else {
                    noc_read_sync(g_cfg.dram_coord[s], ple.conv_hist_addr, TT_DEC_L1_EXTRA_ADDR + s * 46080u, 46080u);
                }
            }
        }
    }
    if (g_cfg.core_idx == 0u && g_cfg.num_leads >= 4u) {
        for (uint32_t l = 0u; l < max_l; ++l) {
            const DecLayerDesc &ld = layers[l];
            if (ld.is_qsa && ld.aux_state_addr != 0u && ld.sub_idx < 12u) {
                const uint32_t l1_t = qsa_l1_tail_addr(ld.sub_idx);
                if (to_dram) {
                    noc_write_async_on(wr_noc, g_cfg.dram_coord[0], ld.aux_state_addr, l1_t, sizeof(DecQsaTail), 6u);
                    noc_wait_id(wr_noc, 6u);
                } else {
                    noc_read_sync(g_cfg.dram_coord[0], ld.aux_state_addr, l1_t, sizeof(DecQsaTail));
                }
            }
        }
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_cache_barrier() {
    ++g_round;
    if (!g_cfg.is_lead) {
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
        wait_round(g_round);
    } else if (g_cfg.core_idx == 0u) {
        for (uint32_t l = 1u; l < g_cfg.num_leads; ++l) {
            wait_exact(TT_DEC_L1_HANDOFF_ADDR + l * 16u, g_round);
        }
        round_collect(g_cfg.num_helpers, g_round);
        round_release(g_round);
    } else {
        post_sequenced(g_cfg.root_noc0, 0u, 0u, 0u, TT_DEC_L1_HANDOFF_ADDR + g_cfg.core_idx * 16u, g_round);
        wait_round(g_round);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_dec_cache_copy(const DecLayerDesc *layers, const DecPleDesc &ple,
                                                                      const DecCmd &cmd) {
    const uint32_t desc_l1 = TT_DEC_L1_SUB_BUF_ADDR;
    const uint32_t pids_l1 = TT_DEC_L1_SUB_BUF_ADDR + 0x100u; // 4 KB: uint16_t[2048]
    const uint32_t wr_noc = g_cfg.is_silicon ? NOC1_BASE : NOC0_BASE;

    ++g_round;
    if (g_cfg.core_idx == 0u) {
        noc_read_sync(g_cfg.dram_coord[0], cmd.arg0, desc_l1, sizeof(Q38CacheCopyDesc));
        const auto &cc = *(const Q38CacheCopyDesc *)desc_l1;
        if (cc.page_ids_dram != 0u && cc.num_copy_pages > 0u) {
            uint32_t n_tot = (cc.mode == TT_Q38_CC_MODE_SAVE) ? (cc.kv_start_page + cc.num_copy_pages)
                                                              : cc.num_copy_pages;
            if (n_tot > TT_Q38_CC_MAX_PAGES) n_tot = TT_Q38_CC_MAX_PAGES;
            const uint32_t pb = ((n_tot * 2u) + 63u) & ~63u;
            noc_read_sync(g_cfg.dram_coord[0], cc.page_ids_dram, pids_l1, pb);
        }
        mcast_all_src_dst(desc_l1, desc_l1, 0x1100u);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }

    const Q38CacheCopyDesc cc = *(const Q38CacheCopyDesc *)desc_l1;
    const auto *pids = (const uint16_t *)pids_l1;
    const bool is_save = (cc.mode == TT_Q38_CC_MODE_SAVE);
    const bool is_rest = (cc.mode == TT_Q38_CC_MODE_RESTORE);
    const bool is_zero = (cc.mode == TT_Q38_CC_MODE_ZERO_SLOT);

    // 1. Optional pre-op L1 -> DRAM flush (for SAVE or SYNC_L1 flush).
    if ((cc.flags & TT_Q38_CC_FLAG_FLUSH_L1) != 0u) {
        if (!g_cfg.is_lead) dec_sync_l1_gdn_conv(layers, cc.num_layers, true, wr_noc);
        else dec_sync_l1_leads(layers, ple, cc.num_layers, true, wr_noc);
        dec_cache_barrier();
    }

    // 2. DRAM-to-DRAM SAVE / RESTORE / ZERO_SLOT (Leads handle PLE + QSA tails + H_res; Helpers handle GDN + KV + idx_k).
    if (is_save || is_rest || is_zero) {
        const uint32_t buf0 = TT_DEC_L1_SCRATCH_ADDR;
        const uint32_t buf1 = TT_DEC_L1_SCRATCH_ADDR + 0x4000u; // 16 KB ping-pong
        if (g_cfg.is_lead) {
            if (is_zero) {
                auto *zp = (uint32_t *)buf0;
                for (uint32_t i = 0u; i < 46080u / 4u; ++i) zp[i] = 0u;
                FENCE_L1();
            }
            if (ple.enabled && ple.conv_hist_addr != 0u) {
                const uint32_t s_lo = (g_cfg.num_leads >= 4u) ? (g_cfg.core_idx < 4u ? g_cfg.core_idx : 4u) : 0u;
                const uint32_t s_hi = (g_cfg.num_leads >= 4u) ? (g_cfg.core_idx < 4u ? g_cfg.core_idx + 1u : 4u) : 4u;
                for (uint32_t s = s_lo; s < s_hi; ++s) {
                    const uint32_t act = ple.conv_hist_addr;
                    const uint32_t pol = cc.pool_ple_hist + cc.snap_slot * 46080u;
                    if (is_zero) {
                        noc_write_async_on(wr_noc, g_cfg.dram_coord[s], act, buf0, 46080u, 6u);
                    } else {
                        noc_read_sync(g_cfg.dram_coord[s], is_save ? act : pol, buf0, 46080u);
                        noc_write_async_on(wr_noc, g_cfg.dram_coord[s], is_save ? pol : act, buf0, 46080u, 6u);
                    }
                    noc_wait_id(wr_noc, 6u);
                }
            }
            if ((cc.flags & TT_Q38_CC_FLAG_COPY_HRES) != 0u && cc.active_hres_addr != 0u && !is_zero) {
                const uint32_t s_lo = (g_cfg.num_leads >= 4u) ? (g_cfg.core_idx < 4u ? g_cfg.core_idx : 4u) : 0u;
                const uint32_t s_hi = (g_cfg.num_leads >= 4u) ? (g_cfg.core_idx < 4u ? g_cfg.core_idx + 1u : 4u) : 4u;
                for (uint32_t s = s_lo; s < s_hi; ++s) {
                    const uint32_t act = cc.active_hres_addr, pol = cc.pool_hres + cc.snap_slot * 10240u;
                    noc_read_sync(g_cfg.dram_coord[s], is_save ? act : pol, buf0, 10240u);
                    noc_write_async_on(wr_noc, g_cfg.dram_coord[s], is_save ? pol : act, buf0, 10240u, 6u);
                    noc_wait_id(wr_noc, 6u);
                }
            }
            const bool split_t = (g_cfg.num_leads >= 8u);
            if (!split_t ? (g_cfg.core_idx == 0u) : (g_cfg.core_idx >= 4u)) {
                const uint32_t pch = cc.snap_slot & 7u, psl = cc.snap_slot >> 3;
                for (uint32_t l = 0u; l < cc.num_layers; ++l) {
                    const DecLayerDesc &ld = layers[l];
                    if (!ld.is_qsa || ld.aux_state_addr == 0u) continue;
                    if (split_t && ((ld.sub_idx & 3u) != (g_cfg.core_idx - 4u))) continue;
                    const uint32_t act = ld.aux_state_addr;
                    const uint32_t pol = cc.pool_qsa_tail + (psl * cc.qsa_layer_cnt + ld.sub_idx) * 10240u;
                    if (is_zero) {
                        noc_write_async_on(wr_noc, g_cfg.dram_coord[0], act, buf0, 10240u, 6u);
                    } else {
                        noc_read_sync(g_cfg.dram_coord[is_save ? 0u : pch], is_save ? act : pol, buf0, 10240u);
                        noc_write_async_on(wr_noc, g_cfg.dram_coord[is_save ? pch : 0u], is_save ? pol : act, buf0,
                                           10240u, 6u);
                    }
                    noc_wait_id(wr_noc, 6u);
                }
            }
        } else {
            const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
            const bool by_ch = (nh >= 64u && (nh % 8u) == 0u);
            const uint32_t ch_me = h & 7u, sub_me = h >> 3, sub_cnt = nh >> 3;
            if (is_zero) {
                auto *zp = (uint32_t *)buf0;
                for (uint32_t i = 0u; i < 8192u / 4u; ++i) zp[i] = 0u;
                FENCE_L1();
            }
            uint32_t job = 0u;
            auto copy_chunk = [&](uint32_t ch, uint32_t src, uint32_t dst, uint32_t bytes) {
                if (is_zero) {
                    noc_write_async_on(wr_noc, g_cfg.dram_coord[ch], dst, buf0, bytes, 6u);
                    if ((++job & 7u) == 0u) noc_wait_id(wr_noc, 6u);
                    return;
                }
                const uint32_t sl = job & 1u, b = sl ? buf1 : buf0;
                noc_wait_id(wr_noc, 6u + sl);
                noc_read_sync(g_cfg.dram_coord[ch], src, b, bytes);
                noc_write_async_on(wr_noc, g_cfg.dram_coord[ch], dst, b, bytes, 6u + sl);
                ++job;
            };
            // 2a. 36L GDN state + conv_hist
            for (uint32_t l = 0u; l < cc.num_layers; ++l) {
                const DecLayerDesc &ld = layers[l];
                if (ld.is_qsa || ld.state_addr == 0u) continue;
                const uint32_t p_st = cc.pool_gdn_state + (cc.snap_slot * cc.gdn_layer_cnt + ld.sub_idx) * 98304u;
                const uint32_t p_cv = cc.pool_gdn_conv + (cc.snap_slot * cc.gdn_layer_cnt + ld.sub_idx) * 3840u;
                for (uint32_t sl = 0u; sl < TT_Q38_GDN_SLICES; ++sl) {
                    const uint32_t vh = sl >> 3, cb = sl & 7u;
                    const bool mine = by_ch ? (cb == ch_me && ((ld.sub_idx * TT_Q38_GDN_V_HEADS + vh) % sub_cnt) == sub_me)
                                            : (((ld.sub_idx * TT_Q38_GDN_SLICES + sl) % nh) == h);
                    if (!mine) continue;
                    const uint32_t a = ld.state_addr + vh * 8192u, p = p_st + vh * 8192u;
                    copy_chunk(cb, is_save ? a : p, is_save ? p : a, 8192u);
                }
                if (ld.aux_state_addr != 0u) {
                    for (uint32_t s = h; s < 160u; s += nh) {
                        const uint32_t a = ld.aux_state_addr + (s >> 3) * 192u, p = p_cv + (s >> 3) * 192u;
                        copy_chunk(s & 7u, is_save ? a : p, is_save ? p : a, 192u);
                    }
                }
            }
            // 2b. CoW 128-token QSA KV & idx_k pages (SAVE or RESTORE only)
            if (!is_zero && cc.num_copy_pages > 0u) {
                const uint32_t kv_pb = 4u * cc.kv_blk_bytes;
                const uint32_t p0 = is_save ? cc.kv_start_page : 0u;
                const uint32_t p1 = p0 + cc.num_copy_pages;
                const uint32_t ik_raw = TT_DEC_L1_SCRATCH_ADDR + 0x8000u; // 4 KB
                const uint32_t ik_stg = TT_DEC_L1_SCRATCH_ADDR + 0x9000u; // 4 KB
                for (uint32_t l = 0u; l < cc.num_layers; ++l) {
                    const DecLayerDesc &ld = layers[l];
                    if (!ld.is_qsa || ld.state_addr == 0u) continue;
                    const uint32_t qi = ld.sub_idx;
                    for (uint32_t p = p0; p < p1; ++p) {
                        const uint32_t pid = pids[p];
                        const uint32_t a_kv = ld.state_addr + p * kv_pb;
                        const uint32_t p_kv = cc.pool_kv_pages + (pid * cc.qsa_layer_cnt + qi) * kv_pb;
                        for (uint32_t ch = 0u; ch < 8u; ++ch) {
                            const bool mine = by_ch ? (ch == ch_me && (((qi * cc.num_copy_pages + (p - p0)) % sub_cnt) == sub_me))
                                                    : ((((qi * cc.num_copy_pages + (p - p0)) * 8u + ch) % nh) == h);
                            if (!mine) continue;
                            copy_chunk(ch, is_save ? a_kv : p_kv, is_save ? p_kv : a_kv, kv_pb);
                        }
                    }
                    noc_wait_id(wr_noc, 6u);
                    noc_wait_id(wr_noc, 7u);
                    if (is_save) {
                        for (uint32_t p = p0; p < p1; ++p) {
                            const uint32_t pid = pids[p], g = p >> 2, r0 = (p & 3u) * 4u;
                            const uint32_t p_ik = cc.pool_ik_pages + (pid * cc.qsa_layer_cnt + qi) * 1024u;
                            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                                const bool mine = by_ch ? (ch == ch_me && (((qi * cc.num_copy_pages + (p - p0)) % sub_cnt) == sub_me))
                                                        : ((((qi * cc.num_copy_pages + (p - p0)) * 8u + ch) % nh) == h);
                                if (!mine) continue;
                                noc_read_sync(g_cfg.dram_coord[ch], ld.idx_k_addr + g * 4096u, ik_stg, 4096u);
                                const auto *t16 = (const uint16_t *)ik_stg;
                                auto *out = (uint16_t *)ik_raw;
                                for (uint32_t r = 0u; r < 4u; ++r)
                                    for (uint32_t kt = 0u; kt < 8u; ++kt)
                                        for (uint32_t i = 0u; i < 16u; ++i)
                                            out[r * 128u + kt * 16u + i] = t16[kt * 256u + i * 16u + r0 + r];
                                FENCE_L1();
                                noc_write_async_on(wr_noc, g_cfg.dram_coord[ch], p_ik, ik_raw, 1024u, 6u);
                                noc_wait_id(wr_noc, 6u);
                            }
                        }
                    } else {
                        const uint32_t n_grp = (p1 + 3u) >> 2;
                        const uint32_t n_blks = cc.prefix_len >> 2;
                        for (uint32_t g = 0u; g < n_grp; ++g) {
                            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                                const bool mine = by_ch ? (ch == ch_me && (((qi * n_grp + g) % sub_cnt) == sub_me))
                                                        : ((((qi * n_grp + g) * 8u + ch) % nh) == h);
                                if (!mine) continue;
                                auto *z32 = (uint32_t *)ik_stg;
                                for (uint32_t w = 0u; w < 1024u; ++w) z32[w] = 0u;
                                const uint32_t valid_lb = (n_blks > ch) ? (((n_blks - 1u - ch) >> 3) + 1u) : 0u;
                                auto *t16 = (uint16_t *)ik_stg;
                                for (uint32_t q = 0u; q < 4u && (g * 4u + q) < p1; ++q) {
                                    const uint32_t pid = pids[g * 4u + q];
                                    const uint32_t p_ik = cc.pool_ik_pages + (pid * cc.qsa_layer_cnt + qi) * 1024u;
                                    noc_read_sync(g_cfg.dram_coord[ch], p_ik, ik_raw, 1024u);
                                    const auto *in = (const uint16_t *)ik_raw;
                                    for (uint32_t r = 0u; r < 4u; ++r) {
                                        const uint32_t row = q * 4u + r;
                                        if (g * 16u + row >= valid_lb) continue;
                                        for (uint32_t kt = 0u; kt < 8u; ++kt)
                                            for (uint32_t i = 0u; i < 16u; ++i)
                                                t16[kt * 256u + i * 16u + row] = in[r * 128u + kt * 16u + i];
                                    }
                                }
                                FENCE_L1();
                                noc_write_async_on(wr_noc, g_cfg.dram_coord[ch], ld.idx_k_addr + g * 4096u, ik_stg,
                                                   4096u, 6u);
                                noc_wait_id(wr_noc, 6u);
                            }
                        }
                    }
                }
            }
            noc_wait_id(wr_noc, 6u);
            noc_wait_id(wr_noc, 7u);
        }
        dec_cache_barrier();
    }

    // 3. Optional post-op DRAM -> L1 load (for RESTORE, ZERO_SLOT, or SYNC_L1 load).
    if ((cc.flags & TT_Q38_CC_FLAG_LOAD_L1) != 0u) {
        if (!g_cfg.is_lead) dec_sync_l1_gdn_conv(layers, cc.num_layers, false, wr_noc);
        else dec_sync_l1_leads(layers, ple, cc.num_layers, false, wr_noc);
        dec_cache_barrier();
    }
}

} // namespace q38dec
