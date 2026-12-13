// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Ultra-Compact Parallel 120-Core On-Device `TT_BM_OP_CACHE_COPY` for Track 2 (`brisc_qwen38_batch_mtp.cpp`):
// - Supports active user slots `uslot = 0..7` (GDN state/conv, 12L+MTP QSA KV/idx_k/tail, PLE conv, H_res)
// - Syncs BOTH `B=1` L1 GDN/conv AND `B>1` L1 `CONV_B8`!
#pragma once

#include "qwen38_bm_mtp_ops.h"
#include "qwen38_cache_fw.h"

namespace q38bm {

[[gnu::noinline, gnu::optimize("Os")]] static void cc_rd_sync(uint32_t ch, uint32_t dram, uint32_t l1, uint32_t len) {
    noc_read_sync(g_cfg.dram_coord[ch], dram, l1, len);
}

[[gnu::noinline, gnu::optimize("Os")]] static void cc_wr_sync(uint32_t ch, uint32_t dram, uint32_t l1, uint32_t len) {
    const uint32_t wn = g_cfg.is_silicon ? NOC1_BASE : NOC0_BASE;
    noc_write_async_on(wn, g_cfg.dram_coord[ch], dram, l1, len, 6u);
    noc_wait_id(wn, 6u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void cc_lead_xfer(uint32_t ch_a, uint32_t a, uint32_t ch_p, uint32_t p,
                                                                uint32_t len, uint32_t buf, uint32_t mode) {
    const bool sv = (mode == TT_Q38_CC_MODE_SAVE);
    if (mode != TT_Q38_CC_MODE_ZERO_SLOT) cc_rd_sync(sv ? ch_a : ch_p, sv ? a : p, buf, len);
    cc_wr_sync(sv ? ch_p : ch_a, sv ? p : a, buf, len);
}

[[gnu::noinline, gnu::optimize("Os")]] static void cc_copy_pp(uint32_t ch, uint32_t a, uint32_t p, uint32_t len,
                                                              uint32_t buf0, uint32_t &job, uint32_t mode) {
    const uint32_t wn = g_cfg.is_silicon ? NOC1_BASE : NOC0_BASE;
    if (mode == TT_Q38_CC_MODE_ZERO_SLOT) {
        noc_write_async_on(wn, g_cfg.dram_coord[ch], a, buf0, len, 6u);
        if ((++job & 7u) == 0u) noc_wait_id(wn, 6u);
        return;
    }
    const bool sv = (mode == TT_Q38_CC_MODE_SAVE);
    const uint32_t sl = job & 1u, b = buf0 + sl * 0x4000u;
    noc_wait_id(wn, 6u + sl);
    noc_read_sync(g_cfg.dram_coord[ch], sv ? a : p, b, len);
    noc_write_async_on(wn, g_cfg.dram_coord[ch], sv ? p : a, b, len, 6u + sl);
    ++job;
}

[[gnu::noinline, gnu::optimize("Os")]] static void cc_drain_wr() {
    const uint32_t wn = g_cfg.is_silicon ? NOC1_BASE : NOC0_BASE;
    noc_wait_id(wn, 6u);
    noc_wait_id(wn, 7u);
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void cc_zero_l1(uint32_t l1, uint32_t bytes) {
    auto *p = (uint32_t *)l1;
    for (uint32_t i = 0u; i < (bytes >> 2); ++i) p[i] = 0u;
    FENCE_L1();
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_sync_l1_slot(const BmLayerDesc *layers, uint32_t max_l,
                                                                   uint32_t uslot, bool to_dram, bool l1_gdn,
                                                                   bool b8_conv) {
    if (g_cfg.is_lead) return;
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers, max_c = (159u / nh) + 1u;
    const uint32_t wn = g_cfg.is_silicon ? NOC1_BASE : NOC0_BASE;
    uint32_t infl = 0u;
    auto io = [&](uint32_t ch, uint32_t dram, uint32_t l1, uint32_t len) {
        if (to_dram) noc_write_async_on(wn, g_cfg.dram_coord[ch], dram, l1, len, 6u);
        else noc_read_async(g_cfg.dram_coord[ch], dram, l1, len, 10u);
        if (++infl == 8u) { noc_wait_id(to_dram ? wn : NOC0_BASE, to_dram ? 6u : 10u); infl = 0u; }
    };
    for (uint32_t l = 0u; l < max_l; ++l) {
        const BmLayerDesc &ld = layers[l];
        if (ld.is_qsa || ld.state_addr == 0u) continue;
        if (l1_gdn) {
            for (uint32_t sl = 0u; sl < TT_Q38_GDN_SLICES; ++sl) {
                const uint32_t gs = ld.sub_idx * TT_Q38_GDN_SLICES + sl;
                if ((gs % nh) == h && (gs / nh) < 31u)
                    io(sl & 7u, ld.state_addr + uslot * ld.state_slot_stride + (sl >> 3) * 8192u,
                       TT_BM_L1_GDN_STATE_ADDR + (gs / nh) * 8192u, 8192u);
            }
        }
        if (ld.aux_state_addr != 0u && (l1_gdn || (b8_conv && nh >= 112u)) && max_c <= 2u) {
            for (uint32_t i = 0u; h + i * nh < 160u; ++i) {
                const uint32_t s = h + i * nh;
                const uint32_t l1_c = l1_gdn ? (TT_BM_L1_GDN_CONV_ADDR + (ld.sub_idx * max_c + i) * 192u)
                                             : (TT_BM_L1_GDN_CONV_B8_ADDR + ((ld.sub_idx * 2u + i) * 8u + uslot) * 192u);
                io(s & 7u, ld.aux_state_addr + uslot * ld.aux_slot_stride + (s >> 3) * 192u, l1_c, 192u);
            }
        }
    }
    noc_wait_id(to_dram ? wn : NOC0_BASE, to_dram ? 6u : 10u);
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_cache_barrier() {
    ++g_round;
    if (!g_cfg.is_lead) {
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
        wait_round(g_round);
    } else if (g_cfg.core_idx == 0u) {
        for (uint32_t l = 1u; l < g_cfg.num_leads; ++l) wait_exact(TT_BM_L1_HANDOFF_ADDR + l * 16u, g_round);
        round_barrier_all(g_cfg.num_helpers, g_round);
    } else {
        post_sequenced(g_cfg.root_noc0, 0u, 0u, 0u, TT_BM_L1_HANDOFF_ADDR + g_cfg.core_idx * 16u, g_round);
        wait_round(g_round);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void cc_ik_xpose(uint16_t *t16, uint16_t *raw, uint32_t r0,
                                                               uint32_t valid_end, bool to_raw) {
    for (uint32_t r = 0u; r < 4u; ++r) {
        if (!to_raw && (r0 + r) >= valid_end) continue;
        for (uint32_t kt = 0u; kt < 8u; ++kt)
            for (uint32_t i = 0u; i < 16u; ++i) {
                uint16_t &a = t16[kt * 256u + i * 16u + r0 + r], &b = raw[r * 128u + kt * 16u + i];
                if (to_raw) b = a; else a = b;
            }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_bm_cache_copy(const BmLayerDesc *layers, const BmPleDesc &ple,
                                                                     const BmCmd &cmd) {
    const uint32_t desc_l1 = TT_BM_L1_SUB_BUF_ADDR, pids_l1 = desc_l1 + 0x100u;
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        cc_rd_sync(0u, cmd.arg0, desc_l1, sizeof(Q38CacheCopyDesc));
        const auto &c0 = *(const Q38CacheCopyDesc *)desc_l1;
        if (c0.page_ids_dram != 0u && c0.num_copy_pages > 0u) {
            uint32_t nt = (c0.mode == TT_Q38_CC_MODE_SAVE) ? (c0.kv_start_page + c0.num_copy_pages)
                                                           : c0.num_copy_pages;
            if (nt > TT_Q38_CC_MAX_PAGES) nt = TT_Q38_CC_MAX_PAGES;
            cc_rd_sync(0u, c0.page_ids_dram, pids_l1, ((nt * 2u) + 63u) & ~63u);
        }
        mcast_all_src_dst(desc_l1, desc_l1, 0x1100u);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }

    const Q38CacheCopyDesc cc = *(const Q38CacheCopyDesc *)desc_l1;
    const auto *pids = (const uint16_t *)pids_l1;
    const bool l1_gdn = ((cmd.flags & TT_BM_FLAG_L1_GDN) != 0u) && (g_cfg.num_helpers >= 112u);
    const bool b8_conv = ((cc.flags & TT_Q38_CC_FLAG_SYNC_B8_CONV) != 0u);
    const uint32_t total_l = cc.has_mtp ? (cc.num_layers + 1u) : cc.num_layers;

    if ((cc.flags & TT_Q38_CC_FLAG_FLUSH_L1) != 0u) {
        bm_sync_l1_slot(layers, cc.num_layers, cc.uslot, true, l1_gdn, b8_conv);
        bm_cache_barrier();
    }
    if (cc.mode <= TT_Q38_CC_MODE_ZERO_SLOT) {
        const bool is_save = (cc.mode == TT_Q38_CC_MODE_SAVE);
        const bool is_zero = (cc.mode == TT_Q38_CC_MODE_ZERO_SLOT);
        if (g_cfg.is_lead) {
            const uint32_t buf0 = TT_BM_L1_LEAD_EXTRA_ADDR;
            if (is_zero) cc_zero_l1(buf0, 46080u);
            const uint32_t s_lo = (g_cfg.num_leads >= 4u) ? (g_cfg.core_idx < 4u ? g_cfg.core_idx : 4u) : 0u;
            const uint32_t s_hi = (g_cfg.num_leads >= 4u) ? (g_cfg.core_idx < 4u ? g_cfg.core_idx + 1u : 4u) : 4u;
            for (uint32_t s = s_lo; s < s_hi; ++s) {
                if (ple.enabled && ple.conv_hist_addr != 0u)
                    cc_lead_xfer(s, ple.conv_hist_addr + cc.uslot * 46080u, s, cc.pool_ple_hist + cc.snap_slot * 46080u,
                                 46080u, buf0, cc.mode);
                if ((cc.flags & TT_Q38_CC_FLAG_COPY_HRES) != 0u && cc.active_hres_addr != 0u && !is_zero)
                    cc_lead_xfer(s, cc.active_hres_addr, s, cc.pool_hres + cc.snap_slot * 10240u, 10240u, buf0, cc.mode);
            }
            const bool split_t = (g_cfg.num_leads >= 8u);
            if (!split_t ? (g_cfg.core_idx == 0u) : (g_cfg.core_idx >= 4u)) {
                for (uint32_t li = 0u; li < total_l; ++li) {
                    const BmLayerDesc &ld = layers[(li == cc.num_layers) ? 48u : li];
                    if (!ld.is_qsa || ld.aux_state_addr == 0u) continue;
                    if (split_t && ((ld.sub_idx & 3u) != (g_cfg.core_idx - 4u))) continue;
                    cc_lead_xfer(cc.uslot & 7u, ld.aux_state_addr + (cc.uslot >> 3) * 10240u, cc.snap_slot & 7u,
                                 cc.pool_qsa_tail + ((cc.snap_slot >> 3) * cc.qsa_layer_cnt + ld.sub_idx) * 10240u,
                                 10240u, buf0, cc.mode);
                }
            }
        } else {
            const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
            const bool by_ch = (nh >= 64u && (nh % 8u) == 0u);
            const uint32_t c0 = by_ch ? (h & 7u) : 0u, c1 = by_ch ? (c0 + 1u) : 8u;
            const uint32_t sub = h >> 3, sc = nh >> 3, buf0 = TT_BM_L1_SCRATCH_ADDR;
            if (is_zero) cc_zero_l1(buf0, 8192u);
            uint32_t job = 0u;
            auto own = [&](uint32_t ch, uint32_t idx) { return by_ch ? ((idx % sc) == sub) : (((idx * 8u + ch) % nh) == h); };
            for (uint32_t l = 0u; l < cc.num_layers; ++l) {
                const BmLayerDesc &ld = layers[l];
                if (ld.is_qsa || ld.state_addr == 0u) continue;
                const uint32_t p_st = cc.pool_gdn_state + (cc.snap_slot * cc.gdn_layer_cnt + ld.sub_idx) * 98304u;
                const uint32_t p_cv = cc.pool_gdn_conv + (cc.snap_slot * cc.gdn_layer_cnt + ld.sub_idx) * 3840u;
                for (uint32_t vh = 0u; vh < TT_Q38_GDN_V_HEADS; ++vh)
                    for (uint32_t cb = c0; cb < c1; ++cb)
                        if (own(cb, ld.sub_idx * TT_Q38_GDN_V_HEADS + vh))
                            cc_copy_pp(cb, ld.state_addr + cc.uslot * ld.state_slot_stride + vh * 8192u,
                                       p_st + vh * 8192u, 8192u, buf0, job, cc.mode);
                if (ld.aux_state_addr != 0u)
                    for (uint32_t s = h; s < 160u; s += nh)
                        cc_copy_pp(s & 7u, ld.aux_state_addr + cc.uslot * ld.aux_slot_stride + (s >> 3) * 192u,
                                   p_cv + (s >> 3) * 192u, 192u, buf0, job, cc.mode);
            }
            if (!is_zero && cc.num_copy_pages > 0u) {
                const uint32_t kv_pb = 4u * cc.kv_blk_bytes;
                const uint32_t p0 = is_save ? cc.kv_start_page : 0u, p1 = p0 + cc.num_copy_pages;
                const uint32_t ik_raw = buf0 + 0x8000u, ik_stg = buf0 + 0x9000u;
                const uint32_t n_grp = (p1 + 3u) >> 2, n_blks = cc.prefix_len >> 2;
                for (uint32_t li = 0u; li < total_l; ++li) {
                    const BmLayerDesc &ld = layers[(li == cc.num_layers) ? 48u : li];
                    if (!ld.is_qsa || ld.state_addr == 0u) continue;
                    const uint32_t qi = ld.sub_idx, u_kv = ld.state_addr + cc.uslot * ld.state_slot_stride;
                    const uint32_t u_ik = ld.idx_k_addr + cc.uslot * ld.aux_slot_stride;
                    for (uint32_t p = p0; p < p1; ++p)
                        for (uint32_t ch = c0; ch < c1; ++ch)
                            if (own(ch, qi * cc.num_copy_pages + (p - p0)))
                                cc_copy_pp(ch, u_kv + p * kv_pb,
                                           cc.pool_kv_pages + (uint32_t(pids[p]) * cc.qsa_layer_cnt + qi) * kv_pb,
                                           kv_pb, buf0, job, cc.mode);
                    cc_drain_wr();
                    const uint32_t cnt_i = is_save ? cc.num_copy_pages : n_grp;
                    for (uint32_t it = 0u; it < cnt_i; ++it) {
                        for (uint32_t ch = c0; ch < c1; ++ch) {
                            if (!own(ch, qi * cnt_i + it)) continue;
                            if (is_save) {
                                const uint32_t p = p0 + it;
                                cc_rd_sync(ch, u_ik + (p >> 2) * 4096u, ik_stg, 4096u);
                                cc_ik_xpose((uint16_t *)ik_stg, (uint16_t *)ik_raw, (p & 3u) * 4u, 16u, true);
                                FENCE_L1();
                                cc_wr_sync(ch, cc.pool_ik_pages + (uint32_t(pids[p]) * cc.qsa_layer_cnt + qi) * 1024u,
                                           ik_raw, 1024u);
                            } else {
                                cc_zero_l1(ik_stg, 4096u);
                                const uint32_t vlb = (n_blks > ch) ? (((n_blks - 1u - ch) >> 3) + 1u) : 0u;
                                const uint32_t vg = (vlb > it * 16u) ? (vlb - it * 16u) : 0u;
                                for (uint32_t q = 0u; q < 4u && (it * 4u + q) < p1; ++q) {
                                    cc_rd_sync(ch,
                                               cc.pool_ik_pages + (uint32_t(pids[it * 4u + q]) * cc.qsa_layer_cnt + qi) * 1024u,
                                               ik_raw, 1024u);
                                    cc_ik_xpose((uint16_t *)ik_stg, (uint16_t *)ik_raw, q * 4u, vg, false);
                                }
                                FENCE_L1();
                                cc_wr_sync(ch, u_ik + it * 4096u, ik_stg, 4096u);
                            }
                        }
                    }
                }
            }
            cc_drain_wr();
        }
        bm_cache_barrier();
    }
    if ((cc.flags & TT_Q38_CC_FLAG_LOAD_L1) != 0u) {
        bm_sync_l1_slot(layers, cc.num_layers, cc.uslot, false, l1_gdn, b8_conv);
        bm_cache_barrier();
    }
}

} // namespace q38bm
