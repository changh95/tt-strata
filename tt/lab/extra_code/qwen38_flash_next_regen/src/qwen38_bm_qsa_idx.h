// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Multi-token single-DRAM-read FPU 16-block QSA indexer + 16-bin Radix Top-512 + union builder
// for Track 2 `brisc_qwen38_batch_mtp.cpp`.
#pragma once

#include "qwen38_bm_qsa_sfpu.h"

namespace q38bm {

struct BmIdxRadix {
    uint32_t prefix;
    uint32_t shift;
    uint32_t done; // 0=continue, 1=emit, 2=all-equal fast exit (0..511), 3=nc<=512
    uint32_t thresh;
    uint32_t need_eq;
    uint32_t prev_sh; // prefix match shift on helper: 23 (exp-exact), 31 (fallback), or prior shift
    uint32_t pad[2];
};
static_assert(sizeof(BmIdxRadix) == 32u);

struct BmIdxPass0 {
    uint32_t loc_min[TT_BM_MAX_MTP_K + 1u];
    uint32_t loc_max[TT_BM_MAX_MTP_K + 1u];
    uint32_t hw[TT_BM_MAX_MTP_K + 1u]
               [16]; // 32 x u16: bin0=0, bin1=small+, bins2..29=e123..136 x 2 mantissa halves, bin30=e137..149, bin31=e>=150
};

[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_idx_setup(uint32_t x_tiled_addr) {
    invalidate_mvmul_cfg();
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(18u, 1u);
    cfg(70u, 0x00000001u);
    cfg(71u, 0u);
    cfg(12u, 64u << 16);
    cfg(64u, (16u << 16) | 0x10u | bf16);
    cfg(65u, (8u << 16) | 16u);
    cfg(72u, bf16);
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    TTI_SETC16(5u, 4u);
    cfg(112u, (512u << 16) | 0x10u | bf16);
    TTI_SETC16(14u, 0x0810u);
    set_base_cfg(L1Base::Unpack1, x_tiled_addr);
    TTI_SETADC(1u, 0u, 2u, 0u);
    TTI_SETADC(1u, 1u, 1u, 0u);
    TTI_SETADC(4u, 0u, 1u, 0u);
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_SETADCXX(1u, 1023u, 0u));
    TTI_SETADCXX(2u, 511u, 0u);
    TTI_SETADCXX(4u, 15u, 0u);
    if (g_mvmul_cfg.replay_dirty) {
        record_mvmul_replays();
    }
    // Record ReLU (slots 0..15) + transp/sum/store (slots 27..31); leaves HiFi2 math64 (19..26) intact!
    g_mvmul_cfg.replay_dirty = true;
    TTI_REPLAY(0u, 16u, 0u, 1u);
    for (uint32_t r = 0u; r < 4u; ++r) {
        TTI_SFPENCC(3u, 0u, 0u, 10u);
        tensix_instruction(TT_OP_SFPSETCC(0u, r, 0u, 0u));
        tensix_instruction(TT_OP_SFPLOADI(r, 0u, 0u));
        TTI_SFPENCC(0u, 0u, 0u, 10u);
    }
    TTI_REPLAY(27u, 5u, 0u, 1u);
    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    TTI_SFPADD(10u, 0u, 3u, 0u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
}

[[gnu::noinline, gnu::optimize("O2")]] static void bm_qsa_idx_launch_16blks(uint32_t stage_bf16, uint32_t x_addr, uint32_t out_f32,
                                                       bool new_stage = true) {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK);
    if (new_stage) {
        set_base_pipelined(L1Base::Unpack0, stage_bf16);
    }
    set_base_pipelined(L1Base::Unpack1, x_addr);
    set_base_pipelined(L1Base::Pack, out_f32);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);
    for (uint32_t g = 0u; g < 2u; ++g) {
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
        TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_REPLAY(19u, 8u, 0u, 0u); // Row8 HiFi2 math64!
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    // Fold rows + replayed ReLU (0..15) + replayed 4-head sum (27..31) -> 1 single 256 B PACR!
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPLOAD(2u, 3u, 0u, 8u);
    TTI_SFPLOAD(3u, 3u, 0u, 10u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
    TTI_SFPLOAD(2u, 3u, 0u, 4u);
    TTI_SFPLOAD(3u, 3u, 0u, 6u);
    TTI_SFPLOAD(4u, 3u, 0u, 12u);
    TTI_SFPLOAD(5u, 3u, 0u, 14u);
    TTI_SFPADD(10u, 2u, 4u, 2u, 0u);
    TTI_SFPADD(10u, 3u, 5u, 3u, 0u);
    TTI_REPLAY(0u, 16u, 0u, 0u);
    TTI_REPLAY(27u, 5u, 0u, 0u);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

// Hot -O2 Root packed-u32 histogram sum across n_c (8) channel leaders for 1 token (nc < 65536 = <=256K ctx!).
[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_radix_root_sum_hist(uint32_t stage_l1, uint32_t n_c,
                                                                              uint32_t pkt_str, uint32_t t_off,
                                                                              uint32_t words, uint32_t *hist,
                                                                              uint32_t &g_min, uint32_t &g_max) {
    uint32_t mn = 0xFFFFFFFFu, mx = 0u;
    for (uint32_t i = 0u; i < words * 2u; ++i)
        hist[i] = 0u;
    for (uint32_t c = 0u; c < n_c; ++c) {
        const auto *hdr = (const uint32_t *)(stage_l1 + c * pkt_str + t_off);
        const uint32_t cmin = hdr[0], cmax = hdr[1];
        if (cmin < mn)
            mn = cmin;
        if (cmax > mx)
            mx = cmax;
        const auto *hw = hdr + 4u;
        for (uint32_t w = 0u; w < words; ++w) {
            const uint32_t a = hw[w];
            hist[w * 2u + 0u] += a & 0xFFFFu;
            hist[w * 2u + 1u] += a >> 16;
        }
    }
    g_min = mn;
    g_max = mx;
}

// Fast -O2 O(n) Quickselect tie-resolver for done==4 (<=64 cands) and done==1 (n_src-way sorted block IDs, n_src<=64)!
[[gnu::noinline, gnu::optimize("Os")]] static uint32_t bm_qsa_pick_ties_os(const uint16_t *const *ep, const uint16_t *el, uint32_t n_src,
                                                      uint32_t done, uint32_t need_eq, uint16_t *out_b) {
    uint32_t n_out = 0u;
    if (done == 4u) {
        uint32_t ck[64];
        uint16_t cb[64];
        uint32_t n_cnd = 0u;
        for (uint32_t c = 0u; c < n_src; ++c) {
            const uint32_t se = el[c];
            const uint16_t *p = ep[c];
            for (uint32_t i = 0u; i + 2u < se && n_cnd < 64u; i += 3u) {
                cb[n_cnd] = p[i];
                ck[n_cnd] = uint32_t(p[i + 1u]) | (uint32_t(p[i + 2u]) << 16);
                ++n_cnd;
            }
        }
        const uint32_t want = (need_eq < n_cnd) ? need_eq : n_cnd;
        if (want < n_cnd && want > 0u) {
            // Exact O(n_cnd) iterative Quickselect partitioning top `want` elements into [0..want-1]!
            uint32_t lo = 0u, hi = n_cnd - 1u;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) >> 1;
                const uint32_t pk = ck[mid];
                const uint16_t pb = cb[mid];
                ck[mid] = ck[hi];
                cb[mid] = cb[hi];
                ck[hi] = pk;
                cb[hi] = pb;
                uint32_t st = lo;
                for (uint32_t j = lo; j < hi; ++j) {
                    if (ck[j] > pk || (ck[j] == pk && cb[j] < pb)) {
                        const uint32_t tk = ck[st];
                        ck[st] = ck[j];
                        ck[j] = tk;
                        const uint16_t tb = cb[st];
                        cb[st] = cb[j];
                        cb[j] = tb;
                        ++st;
                    }
                }
                ck[hi] = ck[st];
                cb[hi] = cb[st];
                ck[st] = pk;
                cb[st] = pb;
                if (st == want || st + 1u == want)
                    break;
                if (st < want)
                    lo = st + 1u;
                else
                    hi = st - 1u;
            }
        }
        for (uint32_t k = 0u; k < want; ++k)
            out_b[n_out++] = cb[k];
    } else {
        uint16_t epos[64]{};
        uint32_t cb[64];
        for (uint32_t c = 0u; c < n_src; ++c)
            cb[c] = (el[c] > 0u) ? uint32_t(ep[c][0]) : 0xFFFFFFFFu;
        for (uint32_t k = 0u; k < need_eq; ++k) {
            uint32_t best_c = 0xFFFFFFFFu, best_b = 0xFFFFFFFFu;
            for (uint32_t c = 0u; c < n_src; ++c) {
                if (cb[c] < best_b) {
                    best_b = cb[c];
                    best_c = c;
                }
            }
            if (best_c == 0xFFFFFFFFu)
                break;
            out_b[n_out++] = uint16_t(best_b);
            const uint32_t np = ++epos[best_c];
            cb[best_c] = (np < el[best_c]) ? uint32_t(ep[best_c][np]) : 0xFFFFFFFFu;
        }
    }
    return n_out;
}

// Hot -O2 4x-unrolled u16 L1 copy (hides 5-cycle Baby-RISC L1 load-use stall -> ~7x faster than Os scalar u16 copy!).
[[gnu::noinline, gnu::optimize("O2")]] static void bm_copy_u16_4x(uint16_t *dst, const uint16_t *src, uint32_t n) {
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        const uint16_t a0 = src[i + 0u], a1 = src[i + 1u], a2 = src[i + 2u], a3 = src[i + 3u];
        dst[i + 0u] = a0;
        dst[i + 1u] = a1;
        dst[i + 2u] = a2;
        dst[i + 3u] = a3;
    }
    for (; i < n; ++i)
        dst[i] = src[i];
}

// Parallel multi-peer final assembly + Quickselect on token master (shared by B==1 8-ch AND par_u_qsa 2..56 peers!).
[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_direct_tok_master_o2(uint32_t my_self_pkt, uint32_t peer_recv_base, uint32_t r_emit,
                                                          uint32_t nc_t, const BmIdxRadix &mt, uint16_t *dst,
                                                          uint32_t n_peers = 8u, uint32_t h_slot_base = 32u,
                                                          uint32_t self_idx = 0u) {
    constexpr uint32_t kTokChStr = 1536u;
    const uint32_t target = (nc_t < TT_Q38_IDX_TOP_BLOCKS) ? nc_t : TT_Q38_IDX_TOP_BLOCKS;
    if (mt.done == 2u || mt.done == 3u) {
        for (uint32_t b = 0u; b < target; ++b)
            dst[b] = uint16_t(b);
        return;
    }
    uint32_t n_t = 0u;
    const uint16_t *ep[64];
    uint16_t el[64]{};
    for (uint32_t c = 0u; c < n_peers; ++c) {
        if (c != self_idx)
            wait_exact(TT_BM_L1_HANDOFF_ADDR + (h_slot_base + c) * 16u, r_emit);
        const uint32_t sa = (c == self_idx) ? my_self_pkt : (peer_recv_base + c * kTokChStr);
        const uint32_t hdr = *(const uint32_t *)sa;
        const uint32_t sg = hdr & 0xFFFFu, se = hdr >> 16;
        const auto *sp = (const uint16_t *)(sa + 16u);
        const uint32_t rem = target - n_t;
        const uint32_t cp = (sg < rem) ? sg : rem;
        if (cp > 0u) {
            bm_copy_u16_4x(dst + n_t, sp, cp);
            n_t += cp;
        }
        ep[c] = sp + sg;
        el[c] = uint16_t(se);
    }
    if (mt.done == 1u && mt.need_eq == 0u && n_t < target) {
        uint32_t has[32]{};
        for (uint32_t i = 0u; i < n_t; ++i) {
            const uint32_t b = dst[i];
            if (b < 1024u)
                has[b >> 5] |= (1u << (b & 31u));
        }
        for (uint32_t b = 0u; n_t < target && b < nc_t && b < 1024u; ++b) {
            if (!(has[b >> 5] & (1u << (b & 31u))))
                dst[n_t++] = uint16_t(b);
        }
    } else if (mt.need_eq > 0u && n_t < target) {
        const uint32_t rem = target - n_t;
        const uint32_t want = (mt.need_eq < rem) ? mt.need_eq : rem;
        n_t += bm_qsa_pick_ties_os(ep, el, n_peers, mt.done, want, dst + n_t);
    }
}

// 1-token master pass decision: sums `n_peers` (8 for B==1, u_nh for par_u_qsa) histograms + finds cut_d!
// Shared radix pass-0 / pass-N bin decision (`Os` -> deduplicates master_decide_o2 & radix_user_root!).
[[gnu::noinline, gnu::optimize("Os")]] static BmIdxRadix
bm_qsa_radix_decide_from_hist_os(uint32_t pass, uint32_t step_b, uint32_t bins, const uint32_t hist[32], uint32_t mn,
                                 uint32_t mx, uint32_t rem_cnt, uint32_t nc_t, uint32_t early_lim, uint32_t cur_sh,
                                 uint32_t &prefix, uint32_t &need, uint32_t &above_tot, bool &fill_low_out) {
    fill_low_out = false;
    if (mn == mx) {
        if (above_tot == 0u && rem_cnt == nc_t)
            return {0u, 0u, 2u, mn, need, 0u, {0u, 0u}};
        fill_low_out = (above_tot + rem_cnt == nc_t);
        return {0u, 0u, 1u, mn, fill_low_out ? 0u : need, 0u, {0u, 0u}};
    }
    uint32_t above = 0u, cut_d = 0u;
    for (int32_t d = int32_t(bins) - 1; d >= 0; --d) {
        if (above + hist[d] >= need) {
            cut_d = uint32_t(d);
            break;
        }
        above += hist[d];
    }
    if (pass == 0u) {
        if (cut_d == 0u) {
            if (above == 0u)
                return {0u, 0u, 2u, 0u, need, 0u, {0u, 0u}};
            above_tot = above;
            fill_low_out = true;
            return {0u, 0u, 1u, 0u, 0u, 0u, {0u, 0u}};
        }
        if (cut_d >= 2u && cut_d <= 29u) {
            const uint32_t q = (123u << 1) + (cut_d - 2u);
            if (above + hist[cut_d] == need)
                return {0u, 0u, 1u, (q << 22) - 1u, 0u, 0u, {0u, 0u}};
            if (early_lim > 0u && nc_t <= 34000u && hist[cut_d] <= early_lim)
                return {q, 22u, 4u, q << 22, need - above, 0u, {0u, 0u}};
            prefix = q;
            above_tot += above;
            need -= above;
            return {q, 17u, 0u, 0u, 0u, 22u, {0u, 0u}};
        }
        if (cut_d == 31u && above + hist[31u] == need)
            return {0u, 0u, 1u, (150u << 23) - 1u, 0u, 0u, {0u, 0u}};
        prefix = 0u;
        return {0u, 26u, 0u, 0u, 0u, 31u, {0u, 0u}};
    }
    const uint32_t new_p = (prefix << step_b) | cut_d;
    if (above + hist[cut_d] == need)
        return {new_p, cur_sh, 1u, (new_p << cur_sh) - 1u, 0u, 0u, {0u, 0u}};
    if (cur_sh == 0u)
        return {new_p, 0u, 1u, new_p, need - above, 0u, {0u, 0u}};
    if (early_lim > 0u && nc_t <= 34000u && hist[cut_d] <= early_lim)
        return {new_p, cur_sh, 4u, new_p << cur_sh, need - above, 0u, {0u, 0u}};
    const uint32_t nsh = (cur_sh >= 5u) ? (cur_sh - 5u) : 0u;
    prefix = new_p;
    above_tot += above;
    need -= above;
    return {new_p, nsh, 0u, 0u, 0u, cur_sh, {0u, 0u}};
}

[[gnu::noinline, gnu::optimize("Os")]] static BmIdxRadix bm_qsa_radix_master_decide_o2(uint32_t pass, uint32_t my_self, uint32_t peer_rx,
                                                                  uint32_t r_cnt, uint32_t nc_t, uint32_t early_lim,
                                                                  uint32_t &prefix, uint32_t &need,
                                                                  uint32_t &above_tot, const BmIdxRadix &cur,
                                                                  uint32_t n_peers = 8u, uint32_t h_slot_base = 32u,
                                                                  uint32_t self_idx = 0u) {
    const uint32_t step_b = (pass == 0u) ? 5u : (cur.prev_sh - cur.shift);
    const uint32_t bins = 1u << step_b;
    const uint32_t words = (bins + 1u) >> 1;
    uint32_t hist[32]{};
    const auto *h0 = (const uint32_t *)my_self;
    uint32_t mn = h0[0], mx = h0[1];
    for (uint32_t w = 0u; w < words; ++w) {
        const uint32_t a = h0[4u + w];
        hist[w * 2u + 0u] = a & 0xFFFFu;
        hist[w * 2u + 1u] = a >> 16;
    }
    for (uint32_t c = 0u; c < n_peers; ++c) {
        if (c == self_idx)
            continue;
        wait_exact(TT_BM_L1_HANDOFF_ADDR + (h_slot_base + c) * 16u, r_cnt);
        const auto *hdr = (const uint32_t *)(peer_rx + c * 80u);
        if (hdr[0] < mn)
            mn = hdr[0];
        if (hdr[1] > mx)
            mx = hdr[1];
        const auto *hw = hdr + 4u;
        for (uint32_t w = 0u; w < words; ++w) {
            const uint32_t a = hw[w];
            hist[w * 2u + 0u] += a & 0xFFFFu;
            hist[w * 2u + 1u] += a >> 16;
        }
    }
    uint32_t rem_cnt = 0u;
    for (uint32_t d = 0u; d < bins; ++d)
        rem_cnt += hist[d];
    bool fl = false;
    return bm_qsa_radix_decide_from_hist_os(pass, step_b, bins, hist, mn, mx, rem_cnt, nc_t, early_lim, cur.shift,
                                            prefix, need, above_tot, fl);
}

// Root coordinator for fused 32-bin Pass-0 + batched lockstep 32-bin Radix Top-512 + 8-way channel union / direct lists!
// Reserves 28 rounds r_base..r_base+27 (18 pass rounds + up to 5*2 emit rounds).
// When use_ch==true, writes channel-grouped meta_out directly (returns true -> caller skips qsa_build_user_union!).
[[gnu::noinline, gnu::optimize("Os")]] static bool bm_qsa_radix_user_root(uint32_t r_base, uint32_t pos0, uint32_t R_u,
                                                                          uint32_t msg_l1, uint32_t stage_l1,
                                                                          uint16_t (*tok_sel)[TT_Q38_IDX_TOP_BLOCKS],
                                                                          uint32_t *tok_cnt, BmQsaUserMeta &meta_out,
                                                                          bool direct_tok = false) {
    const uint32_t nh = g_cfg.num_helpers;
    const bool use_ch = (nh >= 64u && (nh % 8u) == 0u);
    const uint32_t n_c = (nh < 64u) ? nh : 64u;
    const uint32_t n_c_pass = n_c;

    uint32_t nc[TT_BM_MAX_MTP_K + 1u]{}, prefix[TT_BM_MAX_MTP_K + 1u]{};
    uint32_t need[TT_BM_MAX_MTP_K + 1u]{}, above_tot[TT_BM_MAX_MTP_K + 1u]{};
    bool fill_lowest[TT_BM_MAX_MTP_K + 1u]{};
    BmIdxRadix msg[TT_BM_MAX_MTP_K + 1u]{};
    for (uint32_t t = 0u; t < R_u; ++t) {
        nc[t] = (pos0 + t + 1u) >> 2;
        need[t] = TT_Q38_IDX_TOP_BLOCKS;
        if (nc[t] <= TT_Q38_IDX_TOP_BLOCKS) {
            msg[t].done = 3u;
            tok_cnt[t] = nc[t];
            if (!use_ch) {
                for (uint32_t b = 0u; b < nc[t]; ++b)
                    tok_sel[t][b] = uint16_t(b);
            }
        }
    }

    if (use_ch) {
        auto *md = (BmIdxRadix *)msg_l1;
        for (uint32_t t = 0u; t < R_u; ++t)
            if (msg[t].done != 0u)
                md[t] = msg[t];
        FENCE_L1();
    }

    for (uint32_t pass = 0u; pass < 9u; ++pass) {
        const uint32_t r_cnt = r_base + pass * 2u, r_bcast = r_cnt + 1u;
        if (use_ch) {
            // 5 token masters (ch==0, sub=0..R_u-1) reduce 8 channels + pick cut_d IN PARALLEL -> ~0.5 us on Root!
            round_collect(R_u, r_cnt);
            mcast_all_src_dst(msg_l1, msg_l1, R_u * sizeof(BmIdxRadix));
            round_release(r_bcast);
            bool all_done = true;
            const auto *md = (const BmIdxRadix *)msg_l1;
            for (uint32_t t = 0u; t < R_u; ++t) {
                msg[t] = md[t];
                if (msg[t].done == 0u)
                    all_done = false;
            }
            if (all_done)
                break;
            continue;
        }
        round_collect(n_c_pass, r_cnt);
        constexpr uint32_t tok_str = 80u;
        const uint32_t pkt_str = R_u * tok_str;
        bool all_done = true;
        for (uint32_t t = 0u; t < R_u; ++t) {
            if (msg[t].done != 0u)
                continue;
            const uint32_t step_b = (pass == 0u) ? 5u : (msg[t].prev_sh - msg[t].shift);
            const uint32_t bins = 1u << step_b;
            const uint32_t words = (bins + 1u) >> 1;
            uint32_t hist[32]{};
            uint32_t g_min = 0xFFFFFFFFu, g_max = 0u;
            bm_qsa_radix_root_sum_hist(stage_l1, n_c, pkt_str, t * tok_str, words, hist, g_min, g_max);
            uint32_t rem_cnt = 0u;
            for (uint32_t d = 0u; d < bins; ++d)
                rem_cnt += hist[d];
            bool fl = false;
            msg[t] = bm_qsa_radix_decide_from_hist_os(pass, step_b, bins, hist, g_min, g_max, rem_cnt, nc[t], 0u,
                                                      msg[t].shift, prefix[t], need[t], above_tot[t], fl);
            if (fl)
                fill_lowest[t] = true;
            if (msg[t].done == 2u) {
                tok_cnt[t] = TT_Q38_IDX_TOP_BLOCKS;
                for (uint32_t b = 0u; b < TT_Q38_IDX_TOP_BLOCKS; ++b)
                    tok_sel[t][b] = uint16_t(b);
            } else if (msg[t].done == 0u) {
                all_done = false;
            }
        }
        auto *md = (BmIdxRadix *)msg_l1;
        for (uint32_t t = 0u; t < R_u; ++t)
            md[t] = msg[t];
        FENCE_L1();
        mcast_all_src_dst(msg_l1, msg_l1, R_u * sizeof(BmIdxRadix));
        round_release(r_bcast);
        if (all_done)
            break;
    }

    if (use_ch) {
        bool any_e = false;
        for (uint32_t t = 0u; t < R_u; ++t)
            any_e = any_e || (msg[t].done == 1u || msg[t].done == 4u);
        if (!any_e) {
            for (uint32_t t = 0u; t < R_u; ++t) {
                const uint32_t lim = (nc[t] < TT_Q38_IDX_TOP_BLOCKS) ? nc[t] : TT_Q38_IDX_TOP_BLOCKS;
                uint16_t *dst =
                    direct_tok ? ((uint16_t *)meta_out.entries + t * TT_Q38_IDX_TOP_BLOCKS) : tok_sel[t];
                for (uint32_t b = 0u; b < lim; ++b)
                    dst[b] = uint16_t(b);
                if (direct_tok)
                    meta_out.ch_cnt[t] = uint16_t(lim);
                else
                    tok_cnt[t] = lim;
            }
            if (direct_tok) {
                meta_out.ch_cnt[7] = 0xFFFFu;
                meta_out.union_cnt = R_u * (TT_Q38_IDX_TOP_BLOCKS / 2u);
                return true;
            }
            return false;
        }
        const uint32_t r_emit = r_base + 18u;
        // 5 token masters (ch==0, sub=0..R_u-1) assemble + Quickselect IN PARALLEL -> meta_out (direct) or tok_sel!
        round_collect(R_u, r_emit);
        round_release(r_emit + 1u);
        for (uint32_t t = 0u; t < R_u; ++t) {
            const uint32_t lim = (nc[t] < TT_Q38_IDX_TOP_BLOCKS) ? nc[t] : TT_Q38_IDX_TOP_BLOCKS;
            if (direct_tok)
                meta_out.ch_cnt[t] = uint16_t(lim);
            else
                tok_cnt[t] = lim;
        }
        if (direct_tok) {
            meta_out.ch_cnt[7] = 0xFFFFu;
            meta_out.union_cnt = R_u * (TT_Q38_IDX_TOP_BLOCKS / 2u);
            return true;
        }
        return false;
    }

    const uint32_t emit_batch = (nh <= 16u) ? R_u : 1u;
    const uint32_t emit_slot_str = 64u + emit_batch * 1088u;
    uint32_t b_idx = 0u;
    for (uint32_t t0 = 0u; t0 < R_u; t0 += emit_batch, ++b_idx) {
        const uint32_t nb = (R_u - t0 < emit_batch) ? (R_u - t0) : emit_batch;
        bool any_e = false;
        for (uint32_t bt = 0u; bt < nb; ++bt)
            any_e = any_e || (msg[t0 + bt].done == 1u);
        if (!any_e)
            continue;
        const uint32_t r_emit = r_base + 18u + b_idx * 2u;
        round_collect(n_c, r_emit);
        uint32_t c_off[64];
        for (uint32_t c = 0u; c < n_c; ++c)
            c_off[c] = 64u;
        for (uint32_t bt = 0u; bt < nb; ++bt) {
            const uint32_t t = t0 + bt;
            if (msg[t].done != 1u)
                continue;
            uint16_t *out_sel = tok_sel[t];
            uint32_t out_n = 0u;
            const uint16_t *eq_ptrs[64];
            uint16_t eq_lens[64]{}, eq_pos[64]{};
            uint32_t cur_b[64];
            for (uint32_t c = 0u; c < n_c; ++c) {
                const uint32_t sa = stage_l1 + c * emit_slot_str;
                const uint32_t hdr = ((const uint32_t *)sa)[bt];
                const uint32_t n_gt = hdr & 0xFFFFu, n_eq = hdr >> 16;
                const auto *gt = (const uint16_t *)(sa + c_off[c]);
                for (uint32_t i = 0u; i < n_gt && out_n < TT_Q38_IDX_TOP_BLOCKS; ++i)
                    out_sel[out_n++] = gt[i];
                eq_ptrs[c] = gt + n_gt;
                eq_lens[c] = uint16_t(n_eq);
                cur_b[c] = (n_eq > 0u) ? uint32_t(eq_ptrs[c][0]) : 0xFFFFFFFFu;
                c_off[c] += (n_gt + n_eq) * 2u;
            }
            if (fill_lowest[t]) {
                uint32_t used_lo[16]{};
                for (uint32_t i = 0u; i < out_n; ++i) {
                    if (out_sel[i] < TT_Q38_IDX_TOP_BLOCKS)
                        used_lo[out_sel[i] >> 5] |= (1u << (out_sel[i] & 31u));
                }
                for (uint32_t b = 0u; out_n < TT_Q38_IDX_TOP_BLOCKS && b < nc[t]; ++b) {
                    if (b >= TT_Q38_IDX_TOP_BLOCKS || !(used_lo[b >> 5] & (1u << (b & 31u))))
                        out_sel[out_n++] = uint16_t(b);
                }
            } else {
                while (out_n < TT_Q38_IDX_TOP_BLOCKS) {
                    uint32_t best_c = 0xFFFFFFFFu, best_b = 0xFFFFFFFFu;
                    for (uint32_t c = 0u; c < n_c; ++c) {
                        if (cur_b[c] < best_b) {
                            best_b = cur_b[c];
                            best_c = c;
                        }
                    }
                    if (best_c == 0xFFFFFFFFu)
                        break;
                    out_sel[out_n++] = uint16_t(best_b);
                    const uint32_t np = ++eq_pos[best_c];
                    cur_b[best_c] = (np < eq_lens[best_c]) ? uint32_t(eq_ptrs[best_c][np]) : 0xFFFFFFFFu;
                }
            }
            tok_cnt[t] = out_n;
        }
        round_release(r_emit + 1u);
    }
    return false;
}

// Hot -O2 Pass-1 / Pass-N helper scan for 480c silicon (`use_ch == true`).
[[gnu::noinline, gnu::optimize("O2")]] static uint32_t bm_qsa_radix_scan_pass_o2(const uint32_t *my_keys, uint16_t *act_idx, uint32_t n_in,
                                                            bool pass1, uint32_t prev_sh, uint32_t pfx, uint32_t sh,
                                                            uint32_t mask, uint16_t *hb, uint32_t &mn_out,
                                                            uint32_t &mx_out) {
    uint32_t mn = 0xFFFFFFFFu, mx = 0u, next_act = 0u;
    if (pass1) {
        uint32_t i = 0u;
        auto chk = [&](uint32_t idx, uint32_t k) {
            if ((k >> prev_sh) == pfx) {
                act_idx[next_act++] = uint16_t(idx);
                if (k < mn)
                    mn = k;
                if (k > mx)
                    mx = k;
                ++hb[(k >> sh) & mask];
            }
        };
        for (; i + 4u <= n_in; i += 4u) {
            const uint32_t k0 = my_keys[i + 0u], k1 = my_keys[i + 1u];
            const uint32_t k2 = my_keys[i + 2u], k3 = my_keys[i + 3u];
            chk(i + 0u, k0);
            chk(i + 1u, k1);
            chk(i + 2u, k2);
            chk(i + 3u, k3);
        }
        for (; i < n_in; ++i)
            chk(i, my_keys[i]);
    } else {
        for (uint32_t ai = 0u; ai < n_in; ++ai) {
            const uint32_t idx = act_idx[ai], k = my_keys[idx];
            if ((k >> prev_sh) == pfx) {
                act_idx[next_act++] = uint16_t(idx);
                if (k < mn)
                    mn = k;
                if (k > mx)
                    mx = k;
                ++hb[(k >> sh) & mask];
            }
        }
    }
    mn_out = mn;
    mx_out = mx;
    return next_act;
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_radix_scan_emit_sim_os(const uint32_t *my_keys,
                                                                                 const uint16_t *my_blks, uint32_t en,
                                                                                 uint32_t nc_lim, uint32_t thresh,
                                                                                 uint32_t hi_thresh, uint32_t need_eq,
                                                                                 uint16_t *gt_buf, uint16_t *eq_buf,
                                                                                 uint32_t &n_gt, uint32_t &n_eq) {
    uint32_t ng = 0u, ne = 0u;
    const bool pack_cnd = (hi_thresh > thresh);
    for (uint32_t i = 0u; i < en; ++i) {
        const uint32_t k = my_keys[i];
        if (k < thresh)
            continue;
        const uint16_t b = my_blks[i];
        if (b >= nc_lim)
            continue;
        if (k > hi_thresh) {
            if (ng < TT_Q38_IDX_TOP_BLOCKS)
                gt_buf[ng++] = b;
        } else if (pack_cnd) {
            if (ne + 3u <= 192u) {
                eq_buf[ne++] = b;
                eq_buf[ne++] = uint16_t(k);
                eq_buf[ne++] = uint16_t(k >> 16);
            }
        } else if (need_eq > 0u && (ne < need_eq || b < eq_buf[ne - 1u])) {
            uint32_t pos = (ne < need_eq) ? ne++ : (need_eq - 1u);
            while (pos > 0u && b < eq_buf[pos - 1u]) {
                eq_buf[pos] = eq_buf[pos - 1u];
                --pos;
            }
            eq_buf[pos] = b;
        }
    }
    n_gt = ng;
    n_eq = ne;
}

// Hot -O2 Emit helper scan (fast branch-free sorted_in silicon path + cold Os ttsim fallback!).
[[gnu::noinline, gnu::optimize("O2")]] static void bm_qsa_radix_scan_emit_o2(const uint32_t *my_keys, const uint16_t *my_blks, uint32_t en,
                                                        uint32_t nc_lim, uint32_t thresh, uint32_t hi_thresh,
                                                        uint32_t need_eq, uint16_t *gt_buf, uint16_t *eq_buf,
                                                        uint32_t &n_gt, uint32_t &n_eq) {
    if (nc_lim != 0xFFFFFFFFu) {
        bm_qsa_radix_scan_emit_sim_os(my_keys, my_blks, en, nc_lim, thresh, hi_thresh, need_eq, gt_buf, eq_buf, n_gt,
                                      n_eq);
        return;
    }
    uint32_t ng = 0u, ne = 0u;
    const bool pack_cnd = (hi_thresh > thresh);
    for (uint32_t i = 0u; i < en; ++i) {
        const uint32_t k = my_keys[i];
        if (k < thresh)
            continue;
        if (k > hi_thresh) {
            if (ng < TT_Q38_IDX_TOP_BLOCKS)
                gt_buf[ng++] = my_blks[i];
        } else if (pack_cnd) {
            if (ne + 3u <= 192u) {
                eq_buf[ne++] = my_blks[i];
                eq_buf[ne++] = uint16_t(k);
                eq_buf[ne++] = uint16_t(k >> 16);
            }
        } else if (ne < need_eq) {
            eq_buf[ne++] = my_blks[i];
        }
    }
    n_gt = ng;
    n_eq = ne;
}

// Hot -O2 1-token channel leader sum across sub_cnt-1 helpers (5-token parallel across sub=0..R_u-1 -> 5x faster!).
[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_radix_ch_sum_1tok_o2(uint32_t pass_ldr, uint32_t my_sub, uint32_t sub_cnt,
                                                          uint32_t r_cnt, uint32_t mn, uint32_t mx,
                                                          const uint32_t *self_hw, uint32_t tx_out) {
    uint32_t acc[16];
    for (uint32_t w = 0u; w < 16u; w += 4u) {
        acc[w + 0u] = self_hw[w + 0u];
        acc[w + 1u] = self_hw[w + 1u];
        acc[w + 2u] = self_hw[w + 2u];
        acc[w + 3u] = self_hw[w + 3u];
    }
    for (uint32_t s = 0u; s < sub_cnt; ++s) {
        if (s == my_sub)
            continue;
        wait_exact(TT_BM_L1_HANDOFF_ADDR + s * 16u, r_cnt);
        const auto *shdr = (const uint32_t *)(pass_ldr + s * 80u);
        if (shdr[0] < mn)
            mn = shdr[0];
        if (shdr[1] > mx)
            mx = shdr[1];
        const auto *sw = shdr + 4u;
        for (uint32_t w = 0u; w < 16u; w += 4u) {
            const uint32_t a0 = sw[w + 0u], a1 = sw[w + 1u], a2 = sw[w + 2u], a3 = sw[w + 3u];
            acc[w + 0u] += a0;
            acc[w + 1u] += a1;
            acc[w + 2u] += a2;
            acc[w + 3u] += a3;
        }
    }
    auto *dp = (uint32_t *)tx_out;
    dp[0] = mn;
    dp[1] = mx;
    for (uint32_t w = 0u; w < 16u; w += 4u) {
        dp[4u + w + 0u] = acc[w + 0u];
        dp[4u + w + 1u] = acc[w + 1u];
        dp[4u + w + 2u] = acc[w + 2u];
        dp[4u + w + 3u] = acc[w + 3u];
    }
    FENCE_L1();
}

// Direct 1-token channel concatenation on sub==t (5-token parallel across 40 cores -> ~2 us!).
[[gnu::noinline, gnu::optimize("Os")]] static uint32_t bm_qsa_ch_concat_1tok_o2(uint32_t my_sub, uint32_t sub_cnt, uint32_t my_tok_pkt,
                                                           uint32_t emit_ldr, uint32_t r_emit, const BmIdxRadix &mt,
                                                           uint32_t tx_out) {
    constexpr uint32_t kTokChStr = 1536u;
    const uint16_t *ep[16];
    uint16_t el[16]{};
    auto *out_u16 = (uint16_t *)(tx_out + 16u);
    uint32_t c_gt = 0u, out_n = 0u;
    for (uint32_t s = 0u; s < sub_cnt; ++s) {
        if (s != my_sub)
            wait_exact(TT_BM_L1_HANDOFF_ADDR + s * 16u, r_emit);
        const uint32_t sa = (s == my_sub) ? my_tok_pkt : (emit_ldr + s * kTokChStr);
        const uint32_t hdr = *(const uint32_t *)sa;
        const uint32_t sg = hdr & 0xFFFFu, se = hdr >> 16;
        const auto *sp = (const uint16_t *)(sa + 16u);
        const uint32_t rem = TT_Q38_IDX_TOP_BLOCKS - c_gt;
        const uint32_t cp = (sg < rem) ? sg : rem;
        if (cp > 0u) {
            bm_copy_u16_4x(out_u16 + out_n, sp, cp);
            out_n += cp;
            c_gt += cp;
        }
        ep[s] = sp + sg;
        el[s] = uint16_t(se);
    }
    uint32_t c_eq = 0u;
    if (mt.done == 4u) {
        for (uint32_t s = 0u; s < sub_cnt; ++s) {
            const uint32_t se = el[s];
            const uint32_t rem = 192u - c_eq;
            const uint32_t cp = (se < rem) ? se : rem;
            if (cp > 0u) {
                bm_copy_u16_4x(out_u16 + out_n, ep[s], cp);
                out_n += cp;
                c_eq += cp;
            }
        }
    } else if (mt.need_eq > 0u) {
        const uint32_t max_eq = (TT_Q38_IDX_TOP_BLOCKS - c_gt < mt.need_eq) ? (TT_Q38_IDX_TOP_BLOCKS - c_gt) : mt.need_eq;
        c_eq = bm_qsa_pick_ties_os(ep, el, sub_cnt, 1u, max_eq, out_u16 + out_n);
        out_n += c_eq;
    }
    *(uint32_t *)tx_out = c_gt | (c_eq << 16);
    FENCE_L1();
    return (16u + out_n * 2u + 15u) & ~15u;
}

// Shared cold-path pass-N scan + packet packer used by BOTH `bm_qsa_radix_user_helper` & `bm_qsa_radix_emit_par`!
[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_radix_build_pass_pkts_os(
    uint32_t pass, uint32_t R_u, bool sorted_in, const uint32_t *my_keys_base, uint32_t key_str,
    const uint16_t *my_blks, const uint32_t nc[TT_BM_MAX_MTP_K + 1u], const uint32_t eff_n[TT_BM_MAX_MTP_K + 1u],
    uint32_t n_act[TT_BM_MAX_MTP_K + 1u], uint16_t *act_base, const BmIdxRadix msg[TT_BM_MAX_MTP_K + 1u],
    const BmIdxPass0 &p0, uint32_t stg_pkt, uint32_t hw_out[TT_BM_MAX_MTP_K + 1u][16],
    uint32_t loc_min[TT_BM_MAX_MTP_K + 1u], uint32_t loc_max[TT_BM_MAX_MTP_K + 1u]) {
    constexpr uint32_t kTokStr = 80u;
    for (uint32_t t = 0u; t < R_u; ++t) {
        for (uint32_t w = 0u; w < 16u; ++w)
            hw_out[t][w] = 0u;
        if (pass == 0u) {
            loc_min[t] = p0.loc_min[t];
            loc_max[t] = p0.loc_max[t];
            for (uint32_t w = 0u; w < 16u; ++w)
                hw_out[t][w] = p0.hw[t][w];
        } else {
            loc_min[t] = 0xFFFFFFFFu;
            loc_max[t] = 0u;
            if (msg[t].done == 0u) {
                const uint32_t *my_keys = my_keys_base + t * key_str;
                uint16_t *act_idx = act_base + t * key_str;
                auto *hb = (uint16_t *)hw_out[t];
                const uint32_t sh = msg[t].shift, prev_sh = msg[t].prev_sh, pfx = msg[t].prefix;
                const uint32_t mask = (1u << (prev_sh - sh)) - 1u;
                uint32_t mn = 0xFFFFFFFFu, mx = 0u, next_act = 0u;
                if (sorted_in || pass > 1u) {
                    next_act = bm_qsa_radix_scan_pass_o2(my_keys, act_idx, (pass == 1u) ? eff_n[t] : n_act[t],
                                                         pass == 1u, prev_sh, pfx, sh, mask, hb, mn, mx);
                } else {
                    const uint32_t en = eff_n[t], nc_t = nc[t];
                    for (uint32_t i = 0u; i < en; ++i) {
                        if (my_blks[i] >= nc_t)
                            continue;
                        const uint32_t k = my_keys[i];
                        if ((k >> prev_sh) == pfx) {
                            act_idx[next_act++] = uint16_t(i);
                            if (k < mn) mn = k;
                            if (k > mx) mx = k;
                            ++hb[(k >> sh) & mask];
                        }
                    }
                }
                n_act[t] = next_act;
                loc_min[t] = mn;
                loc_max[t] = mx;
            }
        }
        auto *sp = (uint32_t *)(stg_pkt + t * kTokStr);
        sp[0] = loc_min[t];
        sp[1] = loc_max[t];
        for (uint32_t w = 0u; w < 16u; w += 4u) {
            sp[4u + w + 0u] = hw_out[t][w + 0u];
            sp[4u + w + 1u] = hw_out[t][w + 1u];
            sp[4u + w + 2u] = hw_out[t][w + 2u];
            sp[4u + w + 3u] = hw_out[t][w + 3u];
        }
    }
    FENCE_L1();
}

// Shared direct-emit 1-token packet builder (returns aligned byte length; writes hdr+gt+eq to `t_pkt`).
[[gnu::noinline, gnu::optimize("Os")]] static uint32_t bm_qsa_radix_build_emit_pkt_os(
    const uint32_t *my_keys, const uint16_t *my_blks, uint32_t en, uint32_t nc_lim, const BmIdxRadix &mt,
    uint32_t t_pkt, uint16_t *eq_buf) {
    const uint32_t thresh = mt.thresh, need_eq = mt.need_eq;
    const uint32_t hi_thresh = (mt.done == 4u) ? (thresh | ((1u << mt.shift) - 1u)) : thresh;
    auto *dp = (uint16_t *)(t_pkt + 16u);
    uint32_t n_gt = 0u, n_eq = 0u;
    bm_qsa_radix_scan_emit_o2(my_keys, my_blks, en, nc_lim, thresh, hi_thresh, need_eq, dp, eq_buf, n_gt, n_eq);
    if (mt.done == 1u && n_gt + n_eq > TT_Q38_IDX_TOP_BLOCKS)
        n_eq = TT_Q38_IDX_TOP_BLOCKS - n_gt;
    *(uint32_t *)t_pkt = n_gt | (n_eq << 16);
    if (n_eq > 0u)
        bm_copy_u16_4x(dp + n_gt, eq_buf, n_eq);
    FENCE_L1();
    return (16u + (n_gt + n_eq) * 2u + 15u) & ~15u;
}

// Helper side of fused 32-bin Pass-0 + batched lockstep 32-bin Radix Top-512 + 8-way channel union / direct lists!
[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_radix_user_helper(const uint32_t *my_keys_base,
                                                                            uint32_t key_str, const uint16_t *my_blks,
                                                                            uint32_t n_sc, uint32_t pos0, uint32_t R_u,
                                                                            uint32_t r_base, uint32_t msg_l1,
                                                                            uint32_t root_stage, const BmIdxPass0 &p0,
                                                                            bool direct_tok = false) {
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const bool use_ch = (nh >= 64u && (nh % 8u) == 0u);
    const uint32_t ch = use_ch ? (h & 7u) : 0u;
    const uint32_t sub = use_ch ? (h >> 3) : h;
    const uint32_t sub_cnt = use_ch ? (nh >> 3) : nh;

    const uint32_t stg_pkt = TT_BM_L1_W_PREFETCH_ADDR;
    const uint32_t pass_ldr =
        TT_BM_L1_W_STAGE_ADDR + 0x08000u;            // 6 KB, strictly disjoint from 8-slot score ring [0..0x8000)!
    const uint32_t emit_ldr = TT_BM_L1_W_STAGE_ADDR; // 128 KB, dead after >=1 r_bcast barrier!
    auto *act_base = (uint16_t *)(TT_BM_L1_SCRATCH_ADDR + 0x04000u);

    uint32_t nc[TT_BM_MAX_MTP_K + 1u]{}, eff_n[TT_BM_MAX_MTP_K + 1u]{}, n_act[TT_BM_MAX_MTP_K + 1u]{};
    BmIdxRadix msg[TT_BM_MAX_MTP_K + 1u]{};
    for (uint32_t t = 0u; t < R_u; ++t) {
        nc[t] = (pos0 + t + 1u) >> 2;
        uint32_t en = n_sc;
        if (use_ch) {
            while (en > 0u && my_blks[en - 1u] >= nc[t])
                --en;
        }
        eff_n[t] = en;
        if (nc[t] <= TT_Q38_IDX_TOP_BLOCKS)
            msg[t].done = 3u;
    }

    uint32_t m_prefix = 0u, m_need = TT_Q38_IDX_TOP_BLOCKS, m_above = 0u;
    for (uint32_t pass = 0u; pass < 9u; ++pass) {
        const uint32_t r_cnt = r_base + pass * 2u, r_bcast = r_cnt + 1u;
        constexpr uint32_t tok_str = 80u;
        const uint32_t pkt_str = R_u * tok_str;
        uint32_t hw[TT_BM_MAX_MTP_K + 1u][16];
        uint32_t loc_min[TT_BM_MAX_MTP_K + 1u], loc_max[TT_BM_MAX_MTP_K + 1u];
        bm_qsa_radix_build_pass_pkts_os(pass, R_u, use_ch, my_keys_base, key_str, my_blks, nc, eff_n, n_act, act_base,
                                        msg, p0, stg_pkt, hw, loc_min, loc_max);
        if (use_ch) {
            // 5-token parallel channel sum: helper sub==t reduces ONLY token t across 13 peers (~1.3 us vs 7.0 us!).
            post_seq_prime(r_cnt);
            for (uint32_t t = 0u; t < R_u; ++t) {
                if (msg[t].done != 0u || sub == t)
                    continue;
                const uint32_t noc = (g_cfg.is_silicon && (((sub ^ t) & 1u) != 0u)) ? NOC1_BASE : NOC0_BASE;
                post_sequenced_primed_on(noc, g_cfg.helper_coords[(t << 3) | ch], pass_ldr + sub * tok_str,
                                         stg_pkt + t * tok_str, tok_str, TT_BM_L1_HANDOFF_ADDR + sub * 16u);
            }
            if (sub < R_u) {
                if (msg[sub].done == 0u) {
                    const uint32_t tx_out = TT_BM_L1_W_PREFETCH_ADDR + 0x2000u;
                    bm_qsa_radix_ch_sum_1tok_o2(pass_ldr, sub, sub_cnt, r_cnt, loc_min[sub], loc_max[sub], hw[sub],
                                                tx_out);
                    const uint32_t ch_rx = TT_BM_L1_W_STAGE_ADDR + 0x0A000u; // 640 B (< 0x20000, disjoint!)
                    if (ch > 0u) {
                        const uint32_t noc = (g_cfg.is_silicon && (ch & 1u)) ? NOC1_BASE : NOC0_BASE;
                        post_sequenced_on(noc, g_cfg.helper_coords[sub << 3], ch_rx + ch * tok_str, tx_out, tok_str,
                                          TT_BM_L1_HANDOFF_ADDR + (32u + ch) * 16u, r_cnt);
                    } else {
                        const BmIdxRadix m_next = bm_qsa_radix_master_decide_o2(
                            pass, tx_out, ch_rx, r_cnt, nc[sub], 64u, m_prefix, m_need, m_above, msg[sub]);
                        const uint32_t m_tx = TT_BM_L1_W_PREFETCH_ADDR + 0x2400u;
                        *(BmIdxRadix *)m_tx = m_next;
                        FENCE_L1();
                        round_contribute(m_tx, msg_l1 + sub * sizeof(BmIdxRadix), sizeof(BmIdxRadix), sub, r_cnt);
                    }
                } else if (ch == 0u) {
                    round_contribute(0u, 0u, 0u, sub, r_cnt);
                }
            }
        } else {
            round_contribute(stg_pkt, root_stage + h * pkt_str, pkt_str, h, r_cnt);
        }
        wait_round(r_bcast);
        bool all_done = true;
        const auto *ms = (const BmIdxRadix *)msg_l1;
        for (uint32_t t = 0u; t < R_u; ++t) {
            msg[t] = ms[t];
            if (msg[t].done == 0u)
                all_done = false;
        }
        if (all_done)
            break;
    }

    const uint32_t emit_batch = (use_ch || nh <= 16u) ? R_u : 1u;
    const uint32_t emit_slot_str = 64u + emit_batch * 1088u;
    auto *gt_buf = (uint16_t *)(TT_BM_L1_W_PREFETCH_ADDR + 0x4800u);
    auto *eq_buf = (uint16_t *)(TT_BM_L1_W_PREFETCH_ADDR + 0x4C00u);
    uint32_t b_idx = 0u;
    for (uint32_t t0 = 0u; t0 < R_u; t0 += emit_batch, ++b_idx) {
        const uint32_t nb = (R_u - t0 < emit_batch) ? (R_u - t0) : emit_batch;
        bool any_e = false;
        for (uint32_t bt = 0u; bt < nb; ++bt)
            any_e = any_e || (msg[t0 + bt].done == 1u || msg[t0 + bt].done == 4u);
        if (!any_e)
            continue;
        const uint32_t r_emit = r_base + 18u + b_idx * 2u;
        if (use_ch) {
            // 5-token parallel direct emit across 40 cores (sub==t owns token t, overlapped send per token!).
            constexpr uint32_t kTokChStr = 1536u;
            post_seq_prime(r_emit);
            for (uint32_t t = 0u; t < R_u; ++t) {
                if (msg[t].done != 1u && msg[t].done != 4u)
                    continue;
                const uint32_t t_pkt = stg_pkt + t * kTokChStr;
                const uint32_t t_bytes = bm_qsa_radix_build_emit_pkt_os(
                    my_keys_base + t * key_str, my_blks, eff_n[t], 0xFFFFFFFFu, msg[t], t_pkt, eq_buf);
                if (sub != t) {
                    const uint32_t noc = (g_cfg.is_silicon && (((sub ^ t) & 1u) != 0u)) ? NOC1_BASE : NOC0_BASE;
                    post_sequenced_primed_on(noc, g_cfg.helper_coords[(t << 3) | ch], emit_ldr + sub * kTokChStr, t_pkt,
                                             t_bytes, TT_BM_L1_HANDOFF_ADDR + sub * 16u);
                }
            }
            if (sub < R_u) {
                const uint32_t tx_out = TT_BM_L1_W_PREFETCH_ADDR + 0x2000u;
                const uint32_t ch_recv = TT_BM_L1_SCRATCH_ADDR + 0x04000u; // 12 KB, dead after radix loop!
                if (msg[sub].done == 1u || msg[sub].done == 4u) {
                    const uint32_t out_b = bm_qsa_ch_concat_1tok_o2(sub, sub_cnt, stg_pkt + sub * kTokChStr, emit_ldr,
                                                                    r_emit, msg[sub], tx_out);
                    if (ch > 0u) {
                        const uint32_t noc = (g_cfg.is_silicon && (ch & 1u)) ? NOC1_BASE : NOC0_BASE;
                        post_sequenced_on(noc, g_cfg.helper_coords[sub << 3], ch_recv + ch * kTokChStr, tx_out, out_b,
                                          TT_BM_L1_HANDOFF_ADDR + (32u + ch) * 16u, r_emit);
                    }
                }
                if (ch == 0u) {
                    const uint32_t final_l1 = TT_BM_L1_W_PREFETCH_ADDR + 0x3000u; // 1024 B (< 0x4800 gt_buf!)
                    bm_qsa_direct_tok_master_o2(tx_out, ch_recv, r_emit, nc[sub], msg[sub], (uint16_t *)final_l1);
                    FENCE_L1();
                    const uint32_t dst_base =
                        direct_tok ? (TT_BM_L1_SUB_BUF_ADDR + kQsaSubMetaOff + uint32_t(offsetof(BmQsaUserMeta, entries)))
                                   : (TT_BM_L1_LEAD_EXTRA_ADDR + 0x20400u);
                    round_contribute(final_l1, dst_base + sub * (TT_Q38_IDX_TOP_BLOCKS * 2u),
                                     TT_Q38_IDX_TOP_BLOCKS * 2u, sub, r_emit);
                }
            }
            wait_round(r_emit + 1u);
            continue;
        }
        auto *my_hdr = (uint32_t *)stg_pkt;
        uint32_t off = 64u;
        for (uint32_t bt = 0u; bt < nb; ++bt) {
            const uint32_t t = t0 + bt;
            if (msg[t].done != 1u && msg[t].done != 4u) {
                my_hdr[bt] = 0u;
                continue;
            }
            const uint32_t thresh = msg[t].thresh, need_eq = msg[t].need_eq, nc_t = nc[t], en = eff_n[t];
            const uint32_t hi_thresh =
                (msg[t].done == 4u) ? (thresh | ((1u << msg[t].shift) - 1u)) : thresh;
            const uint32_t *my_keys = my_keys_base + t * key_str;
            uint32_t n_gt = 0u, n_eq = 0u;
            bm_qsa_radix_scan_emit_o2(my_keys, my_blks, en, nc_t, thresh, hi_thresh, need_eq, gt_buf, eq_buf, n_gt,
                                      n_eq);
            if (msg[t].done == 1u && n_gt + n_eq > TT_Q38_IDX_TOP_BLOCKS)
                n_eq = TT_Q38_IDX_TOP_BLOCKS - n_gt;
            my_hdr[bt] = n_gt | (n_eq << 16);
            auto *dp = (uint16_t *)(stg_pkt + off);
            bm_copy_u16_4x(dp, gt_buf, n_gt);
            bm_copy_u16_4x(dp + n_gt, eq_buf, n_eq);
            off += (n_gt + n_eq) * 2u;
        }
        const uint32_t my_bytes = (off + 15u) & ~15u;
        FENCE_L1();
        round_contribute(stg_pkt, root_stage + h * emit_slot_str, my_bytes, h, r_emit);
        wait_round(r_emit + 1u);
    }
}

} // namespace q38bm
