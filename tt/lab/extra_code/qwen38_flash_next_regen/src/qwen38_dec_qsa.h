// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dedicated B=1 QSA Sparse Indexer Helper (Pipelined FPU 16-block scoring + Exact 64-Bin Radix Top-512)
// and QSA prefetch helper for `brisc_qwen38_decode.cpp`.
#pragma once

#include "qwen38_dec_qsa_idx.h"

namespace q38dec {

[[gnu::noinline]] static void dec_qsa_radix_helper(uint32_t idx_base, uint32_t num_complete, uint32_t r_base) {
    const uint32_t h = g_cfg.helper_idx;
    const uint32_t nh = g_cfg.num_helpers;
    const bool use_ch = (nh >= 64u && (nh % 8u) == 0u);
    const uint32_t ch = use_ch ? (h & 7u) : 0u;
    const uint32_t sub = use_ch ? (h >> 3) : h;
    const uint32_t sub_cnt = use_ch ? (nh >> 3) : nh;

    auto *my_keys = (uint32_t *)(TT_DEC_L1_SCRATCH_ADDR + 0x10000u);
    auto *my_blks = (uint16_t *)(TT_DEC_L1_SCRATCH_ADDR + 0x14000u);
    auto *act_idx = (uint16_t *)(TT_DEC_L1_SCRATCH_ADDR + 0x16000u);
    uint32_t n_sc = 0u;

    // 1. Pipelined FPU 16-block scoring (1 setup, 0 scalar heap pushes!).
    qsa_idx_setup(TT_DEC_L1_SUB_BUF_ADDR + 0x3800u);
    const uint32_t c_lo = use_ch ? ch : 0u;
    const uint32_t c_hi = use_ch ? (ch + 1u) : 8u;
    constexpr uint32_t kSb = 4096u;
    for (uint32_t ci = c_lo; ci < c_hi; ++ci) {
        const uint32_t ch_blks = (num_complete > ci) ? ((num_complete - 1u - ci) / 8u + 1u) : 0u;
        const uint32_t total_g = (ch_blks + 15u) >> 4;
        const uint32_t gcnt = (total_g > sub) ? ((total_g - 1u - sub) / sub_cnt + 1u) : 0u;
        if (gcnt == 0u) {
            continue;
        }
        for (uint32_t i = 0u; i < 2u && i < gcnt; ++i) {
            const uint32_t g = sub + i * sub_cnt;
            noc_read_async(g_cfg.dram_coord[ci], idx_base + g * kSb,
                           TT_DEC_L1_W_STAGE_ADDR + (i & 1u) * TT_DEC_W_SLOT_STRIDE, kSb, i & 1u);
        }
        for (uint32_t i = 0u; i < gcnt; ++i) {
            const uint32_t slot = i & 1u;
            noc_wait_id(NOC0_BASE, slot);
            const uint32_t stage = TT_DEC_L1_W_STAGE_ADDR + slot * TT_DEC_W_SLOT_STRIDE;
            const uint32_t ng = sub + (i + 2u) * sub_cnt;
            const uint32_t na = (i + 2u < gcnt) ? (idx_base + ng * kSb) : 0u;
            const uint32_t nb = (i + 2u < gcnt) ? kSb : 0u;
            qsa_idx_step_16blks(stage, TT_DEC_L1_SCRATCH_ADDR, g_cfg.dram_coord[ci], na, nb, slot);
            const auto *y = (const float *)TT_DEC_L1_SCRATCH_ADDR;
            const uint32_t lb0 = (sub + i * sub_cnt) * 16u;
            const uint32_t cnt = (ch_blks - lb0 < 16u) ? (ch_blks - lb0) : 16u;
            for (uint32_t j = 0u; j < cnt; ++j) {
                const float d0 = y[0u * 16u + j];
                const float d1 = y[1u * 16u + j];
                const float d2 = y[2u * 16u + j];
                const float d3 = y[3u * 16u + j];
                const float tot = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) + (d2 > 0.0f ? d2 : 0.0f) +
                                  (d3 > 0.0f ? d3 : 0.0f);
                uint32_t key = q38_f32_to_u32(tot);
                if (key == 0x80000000u || key >= 0x7F800000u) {
                    key = 0u;
                }
                my_keys[n_sc] = key;
                my_blks[n_sc] = uint16_t((lb0 + j) * 8u + ci);
                ++n_sc;
            }
        }
    }
    qsa_idx_teardown();

    // 2. Exact 16-bin (4-bit, 48 B pkt!) packed-u16 distributed Radix Selection with min==max early exit!
    static constexpr uint32_t kShifts[8] = {27u, 23u, 19u, 15u, 11u, 7u, 3u, 0u};
    static constexpr uint32_t kMasks[8] = {15u, 15u, 15u, 15u, 15u, 15u, 15u, 7u};
    static constexpr uint32_t kPktStr = 48u; // 16 B {min,max,0,0} + 32 B hist (8 u32 words!)
    const uint32_t msg_l1 = TT_DEC_L1_SUB_BUF_ADDR + 0x4000u;
    const uint32_t stg_pkt = TT_DEC_L1_SCRATCH_ADDR + 0x1000u;
    const uint32_t ldr_base = TT_DEC_L1_SCRATCH_ADDR + 0x2000u;

    uint32_t n_act = n_sc;
    uint32_t prefix = 0u;
    DecIdxRadix msg{};
    for (uint32_t pass = 0u; pass < 8u; ++pass) {
        const uint32_t r_cnt = r_base + pass * 2u;
        const uint32_t r_bcast = r_cnt + 1u;
        const uint32_t sh = kShifts[pass];
        const uint32_t mask = kMasks[pass];
        const uint32_t words = (mask + 1u) >> 1;

        uint32_t hw[8]{};
        auto *hb = (uint16_t *)hw;
        uint32_t loc_min = 0xFFFFFFFFu, loc_max = 0u;
        if (pass == 0u) {
            for (uint32_t i = 0u; i < n_sc; ++i) {
                const uint32_t k = my_keys[i];
                if (k < loc_min) {
                    loc_min = k;
                }
                if (k > loc_max) {
                    loc_max = k;
                }
                ++hb[(k >> 27) & 15u];
            }
        } else {
            const uint32_t prev_sh = kShifts[pass - 1u];
            uint32_t next_act = 0u;
            if (pass == 1u) {
                for (uint32_t i = 0u; i < n_sc; ++i) {
                    const uint32_t k = my_keys[i];
                    if ((k >> prev_sh) == prefix) {
                        act_idx[next_act++] = uint16_t(i);
                        if (k < loc_min) {
                            loc_min = k;
                        }
                        if (k > loc_max) {
                            loc_max = k;
                        }
                        ++hb[(k >> sh) & mask];
                    }
                }
            } else {
                for (uint32_t ai = 0u; ai < n_act; ++ai) {
                    const uint32_t idx = act_idx[ai];
                    const uint32_t k = my_keys[idx];
                    if ((k >> prev_sh) == prefix) {
                        act_idx[next_act++] = uint16_t(idx);
                        if (k < loc_min) {
                            loc_min = k;
                        }
                        if (k > loc_max) {
                            loc_max = k;
                        }
                        ++hb[(k >> sh) & mask];
                    }
                }
            }
            n_act = next_act;
        }

        const uint32_t pkt_bytes = 16u + words * 4u;
        if (use_ch) {
            if (sub != 0u) {
                auto *sp = (uint32_t *)stg_pkt;
                sp[0] = loc_min;
                sp[1] = loc_max;
                for (uint32_t w = 0u; w < words; ++w) {
                    sp[4u + w] = hw[w];
                }
                const uint32_t noc = (g_cfg.is_silicon && (sub & 1u)) ? NOC1_BASE : NOC0_BASE;
                post_sequenced_on(noc, g_cfg.helper_coords[ch], ldr_base + sub * kPktStr, stg_pkt, pkt_bytes,
                                  TT_DEC_L1_HANDOFF_ADDR + sub * 16u, r_cnt);
            } else {
                for (uint32_t s = 1u; s < sub_cnt; ++s) {
                    wait_exact(TT_DEC_L1_HANDOFF_ADDR + s * 16u, r_cnt);
                    const auto *shdr = (const uint32_t *)(ldr_base + s * kPktStr);
                    const uint32_t smin = shdr[0], smax = shdr[1];
                    if (smin < loc_min) {
                        loc_min = smin;
                    }
                    if (smax > loc_max) {
                        loc_max = smax;
                    }
                    const auto *sw = shdr + 4u;
                    for (uint32_t w = 0u; w < words; w += 4u) {
                        const uint32_t a0 = sw[w + 0u], a1 = sw[w + 1u], a2 = sw[w + 2u], a3 = sw[w + 3u];
                        hw[w + 0u] += a0;
                        hw[w + 1u] += a1;
                        hw[w + 2u] += a2;
                        hw[w + 3u] += a3;
                    }
                }
                auto *sp = (uint32_t *)stg_pkt;
                sp[0] = loc_min;
                sp[1] = loc_max;
                for (uint32_t w = 0u; w < words; ++w) {
                    sp[4u + w] = hw[w];
                }
                round_contribute(stg_pkt, TT_DEC_L1_ROUND_STAGE_ADDR + ch * kPktStr, pkt_bytes, ch, r_cnt);
            }
        } else {
            auto *sp = (uint32_t *)stg_pkt;
            sp[0] = loc_min;
            sp[1] = loc_max;
            for (uint32_t w = 0u; w < words; ++w) {
                sp[4u + w] = hw[w];
            }
            round_contribute(stg_pkt, TT_DEC_L1_ROUND_STAGE_ADDR + h * kPktStr, pkt_bytes, h, r_cnt);
        }

        wait_round(r_bcast);
        msg = *(const DecIdxRadix *)msg_l1;
        if (msg.done == 2u) {
            return; // Fast uniform-tie exit: Root already filled selected_blocks[0..511]!
        }
        if (msg.done == 1u) {
            break;
        }
        prefix = msg.prefix;
    }

    // 3. Emit exact selected blocks (key > thresh + lowest blk IDs with key == thresh)!
    const uint32_t r_emit = r_base + 16u;
    const uint32_t thresh = msg.thresh;
    const uint32_t need_eq = msg.need_eq;
    auto *gt_buf = (uint16_t *)(TT_DEC_L1_SCRATCH_ADDR + 0x18000u);
    auto *eq_buf = (uint16_t *)(TT_DEC_L1_SCRATCH_ADDR + 0x18400u);
    uint32_t n_gt = 0u, n_eq = 0u;
    for (uint32_t i = 0u; i < n_sc; ++i) {
        const uint32_t k = my_keys[i];
        if (k > thresh) {
            if (n_gt < TT_Q38_IDX_TOP_BLOCKS) {
                gt_buf[n_gt++] = my_blks[i];
            }
        } else if (need_eq > 0u && k == thresh) {
            const uint16_t b = my_blks[i];
            if (use_ch) {
                if (n_eq < need_eq) {
                    eq_buf[n_eq++] = b;
                }
            } else if (n_eq < need_eq || b < eq_buf[n_eq - 1u]) {
                uint32_t pos = (n_eq < need_eq) ? n_eq++ : (need_eq - 1u);
                while (pos > 0u && b < eq_buf[pos - 1u]) {
                    eq_buf[pos] = eq_buf[pos - 1u];
                    --pos;
                }
                eq_buf[pos] = b;
            }
        }
    }

    constexpr uint32_t kEmitStr = 2064u;
    const uint32_t emit_stg = TT_DEC_L1_SCRATCH_ADDR + 0x0800u;
    auto pack_emit = [&](uint32_t dst, const uint16_t *gt, uint32_t ng, const uint16_t *eq, uint32_t ne) {
        *(uint32_t *)dst = ng | (ne << 16);
        auto *dp = (uint16_t *)(dst + 16u);
        for (uint32_t i = 0u; i < ng; ++i) {
            dp[i] = gt[i];
        }
        for (uint32_t i = 0u; i < ne; ++i) {
            dp[ng + i] = eq[i];
        }
        return 16u + ((ng + ne + 7u) & ~7u) * 2u;
    };

    if (use_ch) {
        if (sub != 0u) {
            const uint32_t bytes = pack_emit(emit_stg, gt_buf, n_gt, eq_buf, n_eq);
            const uint32_t noc = (g_cfg.is_silicon && (sub & 1u)) ? NOC1_BASE : NOC0_BASE;
            post_sequenced_on(noc, g_cfg.helper_coords[ch], ldr_base + sub * kEmitStr, emit_stg, bytes,
                              TT_DEC_L1_HANDOFF_ADDR + sub * 16u, r_emit);
        } else {
            auto *ch_gt = (uint16_t *)(TT_DEC_L1_SCRATCH_ADDR + 0x18800u);
            auto *ch_eq = (uint16_t *)(TT_DEC_L1_SCRATCH_ADDR + 0x18C00u);
            uint32_t c_gt = 0u;
            for (uint32_t i = 0u; i < n_gt && c_gt < TT_Q38_IDX_TOP_BLOCKS; ++i) {
                ch_gt[c_gt++] = gt_buf[i];
            }
            const uint16_t *ep[16];
            uint16_t el[16]{};
            uint16_t epos[16]{};
            uint32_t cb[16];
            ep[0] = eq_buf;
            el[0] = uint16_t(n_eq);
            cb[0] = (n_eq > 0u) ? uint32_t(eq_buf[0]) : 0xFFFFFFFFu;
            for (uint32_t s = 1u; s < sub_cnt; ++s) {
                wait_exact(TT_DEC_L1_HANDOFF_ADDR + s * 16u, r_emit);
                const uint32_t sa = ldr_base + s * kEmitStr;
                const uint32_t hdr = *(const uint32_t *)sa;
                const uint32_t sg = hdr & 0xFFFFu;
                const uint32_t se = hdr >> 16;
                const auto *sp = (const uint16_t *)(sa + 16u);
                for (uint32_t i = 0u; i < sg && c_gt < TT_Q38_IDX_TOP_BLOCKS; ++i) {
                    ch_gt[c_gt++] = sp[i];
                }
                ep[s] = sp + sg;
                el[s] = uint16_t(se);
                cb[s] = (se > 0u) ? uint32_t(ep[s][0]) : 0xFFFFFFFFu;
            }
            uint32_t c_eq = 0u;
            while (c_eq < need_eq) {
                uint32_t best_s = 0xFFFFFFFFu, best_b = 0xFFFFFFFFu;
                for (uint32_t s = 0u; s < sub_cnt; ++s) {
                    if (cb[s] < best_b) {
                        best_b = cb[s];
                        best_s = s;
                    }
                }
                if (best_s == 0xFFFFFFFFu) {
                    break;
                }
                ch_eq[c_eq++] = uint16_t(best_b);
                const uint32_t np = ++epos[best_s];
                cb[best_s] = (np < el[best_s]) ? uint32_t(ep[best_s][np]) : 0xFFFFFFFFu;
            }
            const uint32_t bytes = pack_emit(emit_stg, ch_gt, c_gt, ch_eq, c_eq);
            round_contribute(emit_stg, TT_DEC_L1_ROUND_STAGE_ADDR + ch * kEmitStr, bytes, ch, r_emit);
        }
    } else {
        const uint32_t bytes = pack_emit(emit_stg, gt_buf, n_gt, eq_buf, n_eq);
        round_contribute(emit_stg, TT_DEC_L1_ROUND_STAGE_ADDR + h * kEmitStr, bytes, h, r_emit);
    }
}

static inline void qsa_prefetch_first(const DecLayerDesc &ld) {
    if (!g_cfg.is_lead && g_cfg.helper_idx < ld.proj_strips) {
        constexpr uint32_t kSb = TT_Q38_DIM * 17u;
        const uint32_t h = g_cfg.helper_idx;
        noc_read_async(g_cfg.dram_coord[h & 7u], ld.proj_dram_addr + (h >> 3) * kSb, TT_DEC_L1_W_PREFETCH_ADDR, kSb,
                       ID_PREFETCH);
    }
}

} // namespace q38dec
