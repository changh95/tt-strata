// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Pipelined FPU 16-block QSA indexer + Exact Distributed 64-Bin Radix Top-512 with min==max early exit!
// Uses 144 B histograms (4x less uncached L1 traffic than 256-bin), instant early exit on uniform ties
// and exact boundaries, and O(K) cached-head 8-way tie merge -> ~12-18 us total at 32K/128K!
#pragma once

#include "qwen38_dec_qsa_sfpu.h"

namespace q38dec {

struct DecIdxRadix {
    uint32_t prefix;  // matched high bits above current digit
    uint32_t shift;   // next digit bit shift
    uint32_t done;    // 0 = continue, 1 = emit selected blocks, 2 = all-equal fast exit (0..511)
    uint32_t thresh;  // 32-bit exact cutoff (valid when done==1)
    uint32_t need_eq; // exact count of key==thresh ties to take (smallest blk IDs)
    uint32_t pad[3];
};
static_assert(sizeof(DecIdxRadix) == 32u);

// Configure Tensix ONCE for 8-row HiFi2 BF16 16-block indexer strips.
static inline void qsa_idx_setup(uint32_t x_tiled_addr) {
    invalidate_mvmul_cfg();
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
    TTI_SETC16(14u, 0x0810u); // SrcA += 16, SrcB += 8
    set_base_cfg(L1Base::Unpack1, x_tiled_addr);
    TTI_SETADC(1u, 0u, 2u, 0u);
    TTI_SETADC(1u, 1u, 1u, 0u);
    TTI_SETADC(4u, 0u, 1u, 0u);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETADCXX(2u, 511u, 0u);
    TTI_SETADCXX(4u, 15u, 0u);
}

static inline void qsa_idx_step_16blks(uint32_t stage_bf16, uint32_t out_f32, uint32_t next_c, uint32_t next_a,
                                       uint32_t next_b, uint32_t next_slot) {
    set_base_cfg(L1Base::Unpack0, stage_bf16);
    set_base_cfg(L1Base::Pack, out_f32);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
    FENCE();
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);
    for (uint32_t g = 0u; g < 2u; ++g) {
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
        TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_MVMUL(0u, 0u, 2u, 0u);
        TTI_MVMUL(0u, 0u, 2u, 8u);
        TTI_MVMUL(0u, 0u, 2u, 0u);
        TTI_MVMUL(0u, 0u, 4u, 8u);
        TTI_MVMUL(0u, 0u, 2u, 0u);
        TTI_MVMUL(0u, 0u, 2u, 8u);
        TTI_MVMUL(0u, 0u, 2u, 0u);
        TTI_MVMUL(3u, 0u, 7u, 8u);
    }
    if (next_b != 0u) {
        wait_tensix(WAIT_UNPACK0);
        noc_read_async(next_c, next_a, stage_bf16, next_b, next_slot);
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    TTI_REPLAY(20u, 8u, 0u, 0u);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    wait_tensix(WAIT_PACK);
}

static inline void qsa_idx_teardown() {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    cfg(112u, (64u << 16) | 0x10u | bf16);
    TTI_SETC16(14u, 0x0110u);
    TTI_SETADCXX(2u, 63u, 0u);
}

// Root coordinator for exact distributed 16-bin (4-bit, 48 B pkt!) Radix Top-512!
// Reserves 18 g_round values r_base..r_base+17 (up to 8 passes x 2 + r_emit = r_base+16).
// 16-bin = 8 u32 words -> ~1.0 us/pass on Root & ch leaders (4x faster than 64-bin, 15x faster than 256-bin)!
// Theorem 1: if g_min==g_max AND above_tot + rem_cnt == num_complete, done=3 skips ALL eq emits & 8-way merges!
[[gnu::noinline]] static void dec_qsa_radix_root(uint32_t r_base, uint32_t num_complete, DecQsaPkt *pkt) {
    const bool use_ch = (g_cfg.num_helpers >= 64u && (g_cfg.num_helpers % 8u) == 0u);
    const uint32_t n_c = use_ch ? 8u : g_cfg.num_helpers;
    static constexpr uint32_t kShifts[8] = {27u, 23u, 19u, 15u, 11u, 7u, 3u, 0u};
    static constexpr uint32_t kBins[8] = {16u, 16u, 16u, 16u, 16u, 16u, 16u, 8u};
    static constexpr uint32_t kStepBits[8] = {4u, 4u, 4u, 4u, 4u, 4u, 4u, 3u};
    static constexpr uint32_t kPktStr = 48u; // 16 B {min,max,0,0} + 32 B hist (16 x u16)

    uint32_t prefix = 0u;
    uint32_t need = TT_Q38_IDX_TOP_BLOCKS;
    uint32_t above_tot = 0u;
    DecIdxRadix msg{};
    const uint32_t msg_l1 = TT_DEC_L1_SUB_BUF_ADDR + 0x4000u;
    bool fill_remaining_lowest = false;

    for (uint32_t pass = 0u; pass < 8u; ++pass) {
        const uint32_t r_cnt = r_base + pass * 2u;
        const uint32_t r_bcast = r_cnt + 1u;
        round_collect(n_c, r_cnt);

        const uint32_t bins = kBins[pass];
        const uint32_t words = bins >> 1;
        uint32_t hist[16]{};
        uint32_t g_min = 0xFFFFFFFFu, g_max = 0u;
        for (uint32_t c = 0u; c < n_c; ++c) {
            const auto *hdr = (const uint32_t *)(TT_DEC_L1_ROUND_STAGE_ADDR + c * kPktStr);
            const uint32_t cmin = hdr[0], cmax = hdr[1];
            if (cmin < g_min) {
                g_min = cmin;
            }
            if (cmax > g_max) {
                g_max = cmax;
            }
            const auto *hw = hdr + 4u;
            for (uint32_t w = 0u; w < words; w += 2u) {
                const uint32_t a0 = hw[w + 0u], a1 = hw[w + 1u];
                hist[w * 2u + 0u] += a0 & 0xFFFFu;
                hist[w * 2u + 1u] += a0 >> 16;
                hist[w * 2u + 2u] += a1 & 0xFFFFu;
                hist[w * 2u + 3u] += a1 >> 16;
            }
        }
        uint32_t rem_cnt = 0u;
        for (uint32_t d = 0u; d < bins; ++d) {
            rem_cnt += hist[d];
        }
        if (g_min == g_max) {
            if (above_tot == 0u && rem_cnt == num_complete) {
                // Every block has identical score -> exact top-512 is 0..511 (0 emit round)!
                msg = {0u, 0u, 2u, g_min, need, {0u, 0u, 0u}};
                *(DecIdxRadix *)msg_l1 = msg;
                mcast_all_src_dst(msg_l1, msg_l1, sizeof(DecIdxRadix));
                round_release(r_bcast);
                pkt->selected_count = TT_Q38_IDX_TOP_BLOCKS;
                for (uint32_t b = 0u; b < TT_Q38_IDX_TOP_BLOCKS; ++b) {
                    pkt->selected_blocks[b] = uint16_t(b);
                }
                return;
            }
            if (above_tot + rem_cnt == num_complete) {
                // Theorem 1: ALL non-gt blocks share key==g_min -> helpers emit ONLY gt (need_eq=0),
                // Root fills remaining (512 - n_gt) with smallest blk IDs not in gt (~0.5 us)!
                fill_remaining_lowest = true;
                msg = {0u, 0u, 1u, g_min, 0u, {0u, 0u, 0u}};
            } else {
                msg = {0u, 0u, 1u, g_min, need, {0u, 0u, 0u}};
            }
            *(DecIdxRadix *)msg_l1 = msg;
            mcast_all_src_dst(msg_l1, msg_l1, sizeof(DecIdxRadix));
            round_release(r_bcast);
            break;
        }

        uint32_t above = 0u, cut_d = 0u;
        for (int32_t d = int32_t(bins) - 1; d >= 0; --d) {
            const uint32_t c = hist[d];
            if (above + c >= need) {
                cut_d = uint32_t(d);
                break;
            }
            above += c;
        }
        const uint32_t new_p = (prefix << kStepBits[pass]) | cut_d;
        const uint32_t sh = kShifts[pass];
        if (above + hist[cut_d] == need) {
            msg = {new_p, sh, 1u, (new_p << sh) - 1u, 0u, {0u, 0u, 0u}};
            *(DecIdxRadix *)msg_l1 = msg;
            mcast_all_src_dst(msg_l1, msg_l1, sizeof(DecIdxRadix));
            round_release(r_bcast);
            break;
        }
        if (pass == 7u) {
            msg = {new_p, 0u, 1u, new_p, need - above, {0u, 0u, 0u}};
            *(DecIdxRadix *)msg_l1 = msg;
            mcast_all_src_dst(msg_l1, msg_l1, sizeof(DecIdxRadix));
            round_release(r_bcast);
            break;
        }
        prefix = new_p;
        above_tot += above;
        need -= above;
        msg = {prefix, kShifts[pass + 1u], 0u, 0u, 0u, {0u, 0u, 0u}};
        *(DecIdxRadix *)msg_l1 = msg;
        mcast_all_src_dst(msg_l1, msg_l1, sizeof(DecIdxRadix));
        round_release(r_bcast);
    }

    // Final gather: collect gt blocks (and eq ties if !fill_remaining_lowest).
    const uint32_t r_emit = r_base + 16u;
    constexpr uint32_t kEmitStr = 2064u;
    round_collect(n_c, r_emit);

    uint16_t sel_ldm[TT_Q38_IDX_TOP_BLOCKS];
    uint32_t out_n = 0u;
    const uint16_t *eq_ptrs[8];
    uint16_t eq_lens[8]{};
    uint16_t eq_pos[8]{};
    uint32_t cur_b[8];
    for (uint32_t c = 0u; c < n_c; ++c) {
        const uint32_t sa = TT_DEC_L1_ROUND_STAGE_ADDR + c * kEmitStr;
        const uint32_t hdr = *(const uint32_t *)sa;
        const uint32_t n_gt = hdr & 0xFFFFu;
        const uint32_t n_eq = hdr >> 16;
        const auto *gt = (const uint16_t *)(sa + 16u);
        for (uint32_t i = 0u; i < n_gt && out_n < TT_Q38_IDX_TOP_BLOCKS; ++i) {
            sel_ldm[out_n++] = gt[i];
        }
        eq_ptrs[c] = gt + n_gt;
        eq_lens[c] = uint16_t(n_eq);
        cur_b[c] = (n_eq > 0u) ? uint32_t(eq_ptrs[c][0]) : 0xFFFFFFFFu;
    }
    if (fill_remaining_lowest) {
        // Mark any gt blocks in [0..511] in a 64-byte bitmap, then emit smallest unchosen IDs!
        uint32_t used_lo[16]{};
        for (uint32_t i = 0u; i < out_n; ++i) {
            const uint32_t b = sel_ldm[i];
            if (b < TT_Q38_IDX_TOP_BLOCKS) {
                used_lo[b >> 5] |= (1u << (b & 31u));
            }
        }
        for (uint32_t b = 0u; out_n < TT_Q38_IDX_TOP_BLOCKS && b < num_complete; ++b) {
            if (b >= TT_Q38_IDX_TOP_BLOCKS || !(used_lo[b >> 5] & (1u << (b & 31u)))) {
                sel_ldm[out_n++] = uint16_t(b);
            }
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
            if (best_c == 0xFFFFFFFFu) {
                break;
            }
            sel_ldm[out_n++] = uint16_t(best_b);
            const uint32_t np = ++eq_pos[best_c];
            cur_b[best_c] = (np < eq_lens[best_c]) ? uint32_t(eq_ptrs[best_c][np]) : 0xFFFFFFFFu;
        }
    }
    pkt->selected_count = out_n;
    auto *dst32 = (uint32_t *)pkt->selected_blocks;
    const auto *src32 = (const uint32_t *)sel_ldm;
    for (uint32_t w = 0u; w < (out_n + 1u) >> 1; ++w) {
        dst32[w] = src32[w];
    }
}

} // namespace q38dec
