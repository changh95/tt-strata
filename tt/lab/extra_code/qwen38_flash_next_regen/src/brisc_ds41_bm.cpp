// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// tt-strata Q-D D3: the DeepSeek-V4.1-Flash decode image (`_out/brisc_ds41_bm.inc`; docs/tt/deepseek-lab.md "D3-0"). It is built on
// batch_mtp's generic firmware: 8 leads + 112 helpers a chip, rounds, ERISC1 ring collectives, the Tensix MVMUL kernels and their
// SFPU helpers (qwen38_bm_noc/eth/mvmul/mvmul_run/sfpu.h, unchanged), with its own helper L1 (ds41_bm_fw.h) and its own ops.
// brisc_main is batch_mtp's (boot barrier, command loop, image switch); the dispatcher below is DeepSeek's. With TT_DS41_TEST=1 it
// builds the test image (`_out/brisc_ds41_bm_test.inc`) whose component-test ops `tt-lab ds41-bm-check` drives.
// batch_mtp's generic firmware is a header library of static functions; the ones this image does not call yet are not errors here.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "qwen38_bm_sfpu.h"
#include "qwen38_switch_fw.h"
#pragma GCC diagnostic pop
#include "ds41_bm_fw.h"
#include "ds41_sfpu_iq.h"
#include "ds41_mhc_math.h"
#include "ds41_attn_math.h"
#include "ds41_moe_math.h"

extern "C" [[gnu::optimize("Os")]] void *memset(void *dst, int v, size_t n) {
    auto *p = (uint8_t *)dst;
    const uint8_t b = uint8_t(v);
    if ((((uintptr_t)p) & 3u) == 0u && n >= 16u) {
        const uint32_t w = uint32_t(b) * 0x01010101u;
        auto *wp = (uint32_t *)p;
        while (n >= 16u) {
            wp[0] = w;
            wp[1] = w;
            wp[2] = w;
            wp[3] = w;
            wp += 4;
            n -= 16u;
        }
        while (n >= 4u) {
            *wp++ = w;
            n -= 4u;
        }
        p = (uint8_t *)wp;
    }
    for (size_t i = 0u; i < n; ++i) {
        p[i] = b;
    }
    return dst;
}

extern "C" [[gnu::optimize("Os")]] void *memcpy(void *dst, const void *src, size_t n) {
    auto *d = (uint8_t *)dst;
    const auto *s = (const uint8_t *)src;
    if (((((uintptr_t)d) | ((uintptr_t)s)) & 3u) == 0u && n >= 16u) {
        auto *wd = (uint32_t *)d;
        const auto *ws = (const uint32_t *)s;
        while (n >= 16u) {
            const uint32_t v0 = ws[0];
            const uint32_t v1 = ws[1];
            const uint32_t v2 = ws[2];
            const uint32_t v3 = ws[3];
            wd[0] = v0;
            wd[1] = v1;
            wd[2] = v2;
            wd[3] = v3;
            wd += 4;
            ws += 4;
            n -= 16u;
        }
        while (n >= 4u) {
            *wd++ = *ws++;
            n -= 4u;
        }
        d = (uint8_t *)wd;
        s = (const uint8_t *)ws;
    }
    for (size_t i = 0u; i < n; ++i) {
        d[i] = s[i];
    }
    return dst;
}

namespace ds41bm {

using namespace q38bm;

#include "ds41_prof.h"
#include "ds41_mhc.h"
#include "ds41_attn.h"
#include "ds41_moe.h"
#include "ds41_tail.h"
#include "ds41_forward.h"
#if !defined(TT_DS41_TEST)
#include "ds41_verify.h"
#include "ds41_dspark_fw.h"
#endif
#include "ds41_iqdec.h"
#include "ds41_pf.h"

#if defined(TT_DS41_TEST)
// Phase S2-0b: 32-lane Blackhole SFPU unpack microbenchmark (2-bit, base-3 5-in-8b IQ1_M, base-6 3-in-8b IQ2_*, 3-bit) -> BF16 strip!
// Hardware layout verified on BH silicon:
//   - UNPACK0 (FP32) + SFPLOAD(mod0=3, FP32) preserves all 32 raw bits in LReg!
//   - 1 block = 64 words (256 B) = 4 Dst rows = 2 SFPU 32-lane vectors (half 0 at dst_row+0: 4x8 cols 0..7; half 1 at dst_row+2: cols 8..15).
//   - Input per super-chunk = 3 blocks (768 B): [codes 256B (2 SFPU vecs)][scale 256B][offset 256B] -> unpacks 2 * k_vecs SFPU vectors!
//     mode 0: 2-bit  (16 vecs/half -> 32 vecs = 4 tiles = 2,048 B BF16 per 768 B; 80 chunks/K=5120)
//     mode 1: 3-bit  ( 8 vecs/half -> 16 vecs = 2 tiles = 1,024 B BF16 per 768 B; 160 chunks/K=5120)
//     mode 2: base-6 (12 vecs/half -> 24 vecs = 3 tiles = 1,536 B BF16 per 768 B; 107 chunks/K=5120)
//     mode 3: base-3 (20 vecs/half -> 40 vecs = 5 tiles = 2,560 B BF16 per 768 B; 64 chunks/K=5120)
//   - v2: 2-bank Dst double-buffering (Bank 0 out=Dst[0..79] in=Dst[160..171], Bank 1 out=Dst[80..159] in=Dst[176..187]),
//     L11/L12/L14 constants, 7-8 insn REPLAY with SFPSTORE+INCRWC inside replay (0 BRISC inner-loop overhead!), -O2!
[[gnu::noinline, gnu::optimize("O2")]] static void run_ds41_sfpu_iq_test(const BmCmd &cmd, volatile BmStatus &st) {
    const uint32_t dram = cmd.arg0, mode = cmd.arg1, cols = cmd.arg2, n_strips = cmd.arg3, flags = cmd.arg4;
    const bool do_fpu = (flags & 1u) != 0u;
    const bool real_siq = (flags & 2u) != 0u;
    const uint32_t rows = cmd.rows ? cmd.rows : 5u;
    const uint32_t n_tiles = cols / 16u;
    const uint32_t out_bf16_bytes = n_tiles * 512u;

    if (real_siq) {
        const uint32_t strip_in_bytes = ds41_siq_strip_bytes(mode, cols);
        if (do_fpu) {
            ds41_root_load_mcast(cmd.layer_end, TT_BM_L1_X_ACT_ADDR, n_tiles * 256u);
        }
        ++g_round;
        if (!g_cfg.is_lead) {
            round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
            wait_round(g_round);
        } else if (g_cfg.core_idx == 0u) {
            round_barrier_all(g_cfg.num_helpers, g_round);
        } else {
            wait_round(g_round);
        }
        const uint32_t t0 = wall_clock_lo();
        ++g_round;
        const uint32_t seq = g_round;
        if (!g_cfg.is_lead) {
            const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
            const uint32_t count = (n_strips > h) ? ((n_strips - 1u - h) / nh + 1u) : 0u;
            const uint32_t in_slot[2] = {TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE,
                                         TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE + 0x14000u};
            const uint32_t bf16_out = TT_DS41_L1_W_STAGE_ADDR;
            if (count > 0u) {
                for (uint32_t i = 0u; i < 2u && i < count; ++i) {
                    const uint32_t s = h + i * nh;
                    noc_read_async(g_cfg.dram_coord[s & 7u], dram + (s >> 3) * strip_in_bytes, in_slot[i & 1u], strip_in_bytes,
                                   i & 1u);
                }
                ds41_siq_prepare(mode, do_fpu);
                if (!do_fpu) {
                    sfpu_setup_f32(true);
                }
                for (uint32_t i = 0u; i < count; ++i) {
                    const uint32_t slot = i & 1u;
                    noc_wait_id(NOC0_BASE, slot);
                    if (do_fpu) {
                        sfpu_setup_f32(true);
                    }
                    ds41_siq_unpack_strip(mode, in_slot[slot], bf16_out, cols);
                    if (i + 2u < count) {
                        const uint32_t ns = h + (i + 2u) * nh;
                        noc_read_async(g_cfg.dram_coord[ns & 7u], dram + (ns >> 3) * strip_in_bytes, in_slot[slot],
                                       strip_in_bytes, slot);
                    }
                    if (do_fpu) {
                        mvmul_setup(TT_Q38_WFMT_BF16, n_tiles, TT_BM_L1_X_ACT_ADDR, true, false);
                        mvmul_strip_hifi2(bf16_out, TT_DS41_L1_GEN_SCRATCH_ADDR, n_tiles, TT_Q38_WFMT_BF16, false);
                    }
                    if (h == 0u && i == 0u) {
                        if (do_fpu) {
                            noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + 0x30000u, TT_DS41_L1_GEN_SCRATCH_ADDR,
                                            rows * 64u, ID_SYNC);
                        }
                        noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR, bf16_out, out_bf16_bytes, ID_SYNC);
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                    }
                }
                ds41_siq_finish();
            }
            round_contribute(0u, 0u, 0u, h, seq);
            wait_round(seq);
        } else if (g_cfg.core_idx == 0u) {
            round_barrier_all(g_cfg.num_helpers, seq);
            st.total_cycles = wall_clock_lo() - t0;
        } else {
            wait_round(seq);
        }
        return;
    }

    const uint32_t k_vecs = (mode == 0u) ? 16u : (mode == 1u ? 8u : (mode == 2u ? 12u : 20u));
    const uint32_t n_half_vecs = n_tiles * 4u;                            // pairs of (half 0, half 1) SFPU vectors
    const uint32_t n_chunks = (n_half_vecs + k_vecs - 1u) / k_vecs;
    const uint32_t strip_in_bytes = n_chunks * 768u;

    if (do_fpu) {
        ds41_root_load_mcast(cmd.layer_end, TT_BM_L1_X_ACT_ADDR, n_tiles * 256u);
    }
    ++g_round;
    if (!g_cfg.is_lead) {
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
        wait_round(g_round);
    } else if (g_cfg.core_idx == 0u) {
        round_barrier_all(g_cfg.num_helpers, g_round);
    } else {
        wait_round(g_round);
    }

    const uint32_t t0 = wall_clock_lo();
    ++g_round;
    const uint32_t seq = g_round;
    if (!g_cfg.is_lead) {
        const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
        const uint32_t count = (n_strips > h) ? ((n_strips - 1u - h) / nh + 1u) : 0u;
        const bool can_db = (strip_in_bytes <= 0x14000u);
        const uint32_t in_slot[2] = {TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE,
                                     TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE + (can_db ? 0x14000u : 0u)};
        const uint32_t bf16_out = TT_DS41_L1_W_STAGE_ADDR;
        if (count > 0u) {
            const uint32_t n_pre = can_db ? ((count < 2u) ? count : 2u) : 1u;
            for (uint32_t i = 0u; i < n_pre; ++i) {
                const uint32_t s = h + i * nh;
                noc_read_async(g_cfg.dram_coord[s & 7u], dram + (s >> 3) * strip_in_bytes, in_slot[i & 1u], strip_in_bytes, i & 1u);
            }
            // Record 2 bank-specific SFPU replay macros ONCE per command in slots 0..7 (Bank 0, out=Dst[0..79]) and
            // slots 8..15 (Bank 1, out=Dst[80..159]), keeping slots 16..26 (BF16 HiFi2 mvmul) untouched!
            if (do_fpu && g_mvmul_cfg.replay_dirty) {
                record_mvmul_replays();
            }
            if (mode == 0u || mode == 1u) {
                const uint32_t mask = (mode == 0u) ? 3u : 7u;
                const int32_t sh = (mode == 0u) ? -2 : -3;
                tensix_instruction(TT_OP_SFPLOADI(6u, 2u, mask));
                for (uint32_t b = 0u; b < 2u; ++b) {
                    const uint32_t ob = b * 80u;
                    tensix_instruction(TT_OP_REPLAY(b * 8u, 8u, 0u, 1u));
                    TTI_SFPMOV(0u, 0u, 1u, 0u);
                    TTI_SFPAND(0u, 6u, 1u, 1u);
                    tensix_instruction(TT_OP_SFPSHFT(sh & 0xFFFu, 0u, 0u, 1u));
                    TTI_SFPCAST(1u, 1u, 0u);
                    TTI_SFPNOP;
                    TTI_SFPMAD(1u, 4u, 5u, 1u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, ob));
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                }
            } else {
                const bool b6 = (mode == 2u);
                // L6 = 0xFF, L7 = 1/6 or 1/3, L11 = -2.5/6 or -1/3, L12 = kMagic (12582912.0f), L14 = -6.0f or -3.0f
                TTI_SFPLOADI(6u, 2u, 255u);
                tensix_instruction(TT_OP_SFPLOADI(7u, 8u, b6 ? 0x3E2Au : 0x3EAAu));
                TTI_SFPLOADI(7u, 10u, 0xAAABu);
                tensix_instruction(TT_OP_SFPLOADI(0u, 0u, b6 ? 0xBED5u : 0xBEABu));
                TTI_SFPCONFIG(0u, 11u, 0u);
                TTI_SFPLOADI(0u, 0u, 0x4B40u);
                TTI_SFPCONFIG(0u, 12u, 0u);
                tensix_instruction(TT_OP_SFPLOADI(0u, 0u, b6 ? 0xC0C0u : 0xC040u));
                TTI_SFPCONFIG(0u, 14u, 0u);
                for (uint32_t b = 0u; b < 2u; ++b) {
                    const uint32_t ob = b * 80u;
                    tensix_instruction(TT_OP_REPLAY(b * 8u, 8u, 0u, 1u));
                    TTI_SFPMAD(2u, 7u, 11u, 1u, 0u);                      // L1 = xf/B - bias
                    TTI_SFPADD(10u, 1u, 12u, 1u, 0u);                     // L1 = round_rne(q) + kMagic
                    TTI_SFPADD(10u, 1u, 12u, 1u, 2u);                     // L1 = q
                    TTI_SFPMAD(1u, 14u, 2u, 3u, 0u);                      // L3 = xf - B*q = r
                    TTI_SFPMOV(0u, 1u, 2u, 0u);                           // L2 = q
                    TTI_SFPMAD(3u, 4u, 5u, 3u, 0u);                       // L3 = r * scale + offset
                    tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, ob));   // Dst[RWC + ob] = L3
                    TTI_INCRWC(0u, 4u, 0u, 0u);                           // RWC += 4
                }
            }
            if (!do_fpu) {
                sfpu_setup_f32(true);
            }
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t slot = can_db ? (i & 1u) : 0u;
                noc_wait_id(NOC0_BASE, slot);
                if (do_fpu) {
                    sfpu_setup_f32(true);
                }
                // Streaming PACR: set L1Base::Pack ONCE per strip! Intermediate chunks use AddrMod1 (last=0) so CH1_Y
                // auto-advances across the whole strip with ZERO STALL_CFG/THCON or set_base_pipelined per chunk!
                set_base_pipelined(L1Base::Pack, bf16_out);
                TTI_NOP; TTI_NOP; TTI_NOP;
                TTI_SETADC(4u, 1u, 1u, 0u);
                auto pack_bank = [&](uint32_t out_base, uint32_t blks, bool is_first, bool is_last) {
                    if (!is_first) {
                        TTI_STALLWAIT(STALL_THCON, WAIT_PACK);
                    }
                    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, out_base));
                    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
                    const uint32_t n_cont = is_last ? (blks - 1u) : blks;
                    for (uint32_t b = 0u; b < n_cont; ++b) {
                        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
                    }
                    if (is_last) {
                        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
                    }
                };
                uint32_t hv_done = 0u;
                uint32_t cur_in = in_slot[slot];
                // Prefetch chunk 0 into Bank 0 input Dst[160..171]
                sfpu_unpack_f32_pipelined(cur_in, 3u, 160u, false);
                for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                    const uint32_t p = ch & 1u;
                    const uint32_t ib = p ? 176u : 160u;
                    const uint32_t ob = p ? 80u : 0u;
                    const uint32_t rp = p * 8u;
                    const uint32_t rem = n_half_vecs - hv_done;
                    const uint32_t nv = (rem < k_vecs) ? rem : k_vecs;
                    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
                    if (ch >= 1u) {
                        TTI_STALLWAIT(STALL_UNPACK, WAIT_SFPU);
                    }
                    if (ch + 1u < n_chunks) {
                        sfpu_unpack_f32_pipelined(cur_in + 768u, 3u, (1u - p) ? 176u : 160u, true);
                    }
                    if (ch >= 2u) {
                        TTI_STALLWAIT(STALL_SFPU, WAIT_PACK);
                    }
                    if (mode == 0u || mode == 1u) {
                        for (uint32_t half = 0u; half < 2u; ++half) {
                            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                            if (half) TTI_INCRWC(0u, 2u, 0u, 0u);
                            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ib));
                            tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, ib + 4u));
                            tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, ib + 8u));
                            for (uint32_t lv = 0u; lv < nv; ++lv) {
                                tensix_instruction(TT_OP_REPLAY(rp, 8u, 0u, 0u));
                            }
                        }
                    } else if (mode == 2u) {
                        for (uint32_t half = 0u; half < 2u; ++half) {
                            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                            if (half) TTI_INCRWC(0u, 2u, 0u, 0u);
                            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ib));
                            tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, ib + 4u));
                            tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, ib + 8u));
                            if (nv == 12u) {
                                for (uint32_t by = 0u; by < 4u; ++by) {
                                    TTI_SFPMOV(0u, 0u, 2u, 0u);
                                    TTI_SFPAND(0u, 6u, 2u, 1u);
                                    TTI_SFPSHFT((-8) & 0xFFFu, 0u, 0u, 1u);
                                    TTI_SFPCAST(2u, 2u, 0u);
                                    TTI_SFPNOP;
                                    tensix_instruction(TT_OP_REPLAY(rp, 8u, 0u, 0u));
                                    tensix_instruction(TT_OP_REPLAY(rp, 8u, 0u, 0u));
                                    TTI_SFPMAD(2u, 4u, 5u, 3u, 0u);
                                    tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, ob));
                                    TTI_INCRWC(0u, 4u, 0u, 0u);
                                }
                            } else {
                                uint32_t v = 0u;
                                for (uint32_t by = 0u; by < 4u && v < nv; ++by) {
                                    TTI_SFPMOV(0u, 0u, 2u, 0u);
                                    TTI_SFPAND(0u, 6u, 2u, 1u);
                                    TTI_SFPSHFT((-8) & 0xFFFu, 0u, 0u, 1u);
                                    TTI_SFPCAST(2u, 2u, 0u);
                                    TTI_SFPNOP;
                                    for (uint32_t dg = 0u; dg < 3u && v < nv; ++dg, ++v) {
                                        if (dg < 2u) {
                                            tensix_instruction(TT_OP_REPLAY(rp, 8u, 0u, 0u));
                                        } else {
                                            TTI_SFPMAD(2u, 4u, 5u, 3u, 0u);
                                            tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, ob));
                                            TTI_INCRWC(0u, 4u, 0u, 0u);
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        for (uint32_t half = 0u; half < 2u; ++half) {
                            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                            if (half) TTI_INCRWC(0u, 2u, 0u, 0u);
                            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ib));
                            tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, ib + 4u));
                            tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, ib + 8u));
                            if (nv == 20u) {
                                for (uint32_t by = 0u; by < 4u; ++by) {
                                    TTI_SFPMOV(0u, 0u, 2u, 0u);
                                    TTI_SFPAND(0u, 6u, 2u, 1u);
                                    TTI_SFPSHFT((-8) & 0xFFFu, 0u, 0u, 1u);
                                    TTI_SFPCAST(2u, 2u, 0u);
                                    TTI_SFPNOP;
                                    tensix_instruction(TT_OP_REPLAY(rp, 8u, 0u, 0u));
                                    tensix_instruction(TT_OP_REPLAY(rp, 8u, 0u, 0u));
                                    tensix_instruction(TT_OP_REPLAY(rp, 8u, 0u, 0u));
                                    tensix_instruction(TT_OP_REPLAY(rp, 8u, 0u, 0u));
                                    TTI_SFPMAD(2u, 4u, 5u, 3u, 0u);
                                    tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, ob));
                                    TTI_INCRWC(0u, 4u, 0u, 0u);
                                }
                            } else {
                                uint32_t v = 0u;
                                for (uint32_t by = 0u; by < 4u && v < nv; ++by) {
                                    TTI_SFPMOV(0u, 0u, 2u, 0u);
                                    TTI_SFPAND(0u, 6u, 2u, 1u);
                                    TTI_SFPSHFT((-8) & 0xFFFu, 0u, 0u, 1u);
                                    TTI_SFPCAST(2u, 2u, 0u);
                                    TTI_SFPNOP;
                                    for (uint32_t dg = 0u; dg < 5u && v < nv; ++dg, ++v) {
                                        if (dg < 4u) {
                                            tensix_instruction(TT_OP_REPLAY(rp, 8u, 0u, 0u));
                                        } else {
                                            TTI_SFPMAD(2u, 4u, 5u, 3u, 0u);
                                            tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, ob));
                                            TTI_INCRWC(0u, 4u, 0u, 0u);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    pack_bank(ob, nv, ch == 0u, ch + 1u == n_chunks);
                    cur_in += 768u;
                    hv_done += nv;
                }
                wait_tensix(WAIT_UNPACK0 | WAIT_PACK);
                const uint32_t next_i = i + (can_db ? 2u : 1u);
                if (next_i < count) {
                    const uint32_t ns = h + next_i * nh;
                    noc_read_async(g_cfg.dram_coord[ns & 7u], dram + (ns >> 3) * strip_in_bytes, in_slot[slot], strip_in_bytes, slot);
                }
                if (do_fpu) {
                    mvmul_setup(TT_Q38_WFMT_BF16, n_tiles, TT_BM_L1_X_ACT_ADDR, true, false);
                    mvmul_strip_hifi2(bf16_out, TT_DS41_L1_GEN_SCRATCH_ADDR, n_tiles, TT_Q38_WFMT_BF16, false);
                }
                if (h == 0u && i == 0u) {
                    if (do_fpu) {
                        noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + 0x30000u, TT_DS41_L1_GEN_SCRATCH_ADDR, rows * 64u,
                                        ID_SYNC);
                    }
                    noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR, bf16_out, out_bf16_bytes, ID_SYNC);
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                }
            }
            // Restore L14 = ln(2) and mark mvmul replay dirty (we used slots 0..15)
            TTI_SFPLOADI(0u, 8u, 0x3F31u);
            TTI_SFPLOADI(0u, 10u, 0x7218u);
            TTI_SFPCONFIG(0u, 14u, 0u);
            g_mvmul_cfg.replay_dirty = true;
        }
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (g_cfg.core_idx == 0u) {
        round_barrier_all(g_cfg.num_helpers, seq);
        st.total_cycles = wall_clock_lo() - t0;
    } else {
        wait_round(seq);
    }
}
#endif

#if defined(TT_DS41_TEST)
// D3-5b-1: ds41_pf_mm on a test matrix: arg0 W's DRAM base, arg1 K, arg2 strips, arg3 format, arg4 strip bytes in DRAM, layer_start
// X's DRAM base (channel 0, passes of [4][K/16][8][16] BF16), layer_end Y's DRAM base (strip-major), rows = the tokens m.
// total_cycles = the whole call on the root; bench_errors = 1 if ds41_pf_mm refused the shapes.
[[gnu::noinline, gnu::optimize("Os")]] static void run_ds41_pf_mm_test(const BmCmd &cmd, volatile BmStatus &st) {
    const Ds41PfMm a{cmd.arg0, cmd.arg1, cmd.arg2, cmd.arg3, cmd.arg4, cmd.layer_start, cmd.rows, cmd.layer_end, 0u};
    const uint32_t t0 = wall_clock_lo();
    const bool ok = ds41_pf_mm(a);
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = wall_clock_lo() - t0;
        st.bench_errors = ok ? 0u : 1u;
    }
}
#endif

#if defined(TT_DS41_TEST)
// D3-5b-2: ds41_pf_mhc_pre then ds41_pf_mhc_post over n tokens; arg0 = the Ds41PfMhc (channel 0). total_cycles = both,
// stage_cycles[0] = the pre.
[[gnu::noinline, gnu::optimize("Os")]] static void run_ds41_pf_mhc_test(const BmCmd &cmd, volatile BmStatus &st) {
    ds41_root_load_mcast(cmd.arg0, TT_DS41_L1_ATT_MISC_ADDR, 64u);
    const Ds41PfMhc a = *(const Ds41PfMhc *)TT_DS41_L1_ATT_MISC_ADDR;
    const uint32_t t0 = wall_clock_lo();
    ds41_pf_mhc_pre(a);
    const uint32_t t1 = wall_clock_lo();
    ds41_pf_mhc_post(a);
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = wall_clock_lo() - t0;
        st.stage_cycles[0] = t1 - t0;
    }
}
#endif

#if defined(TT_DS41_TEST)
// D3-5b-3a: ds41_pf_attn_kv for one layer; arg0 = the Ds41PfAttn (channel 0), arg1 = the layer's misc block (16 KB, channel 0).
[[gnu::noinline, gnu::optimize("Os")]] static void run_ds41_pf_kv_test(const BmCmd &cmd, volatile BmStatus &st) {
    ds41_root_load_mcast(cmd.arg1, TT_DS41_L1_ATT_MISC_ADDR, 16384u);
    ds41_root_load_mcast(cmd.arg0, TT_DS41_L1_MHC_PARAMS_ADDR, 64u);
    const Ds41PfAttn p = *(const Ds41PfAttn *)TT_DS41_L1_MHC_PARAMS_ADDR;
    const Ds41AttnDesc a = *(const Ds41AttnDesc *)TT_DS41_L1_ATT_MISC_ADDR;
    const uint32_t t0 = wall_clock_lo();
    ds41_pf_attn_kv(a, p);
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = wall_clock_lo() - t0;
    }
}
#endif

#if defined(TT_DS41_TEST)
// D3-5b-3d: ds41_pf_attn_kv then ds41_pf_attn_core for one layer; args as TT_DS41_OP_PF_KV_TEST (the Ds41PfAttn has qy / woa_x).
// total_cycles = both, stage_cycles[0] = the KV step.
[[gnu::noinline, gnu::optimize("Os")]] static void run_ds41_pf_attn_test(const BmCmd &cmd, volatile BmStatus &st) {
    ds41_root_load_mcast(cmd.arg1, TT_DS41_L1_ATT_MISC_ADDR, 16384u);
    ds41_root_load_mcast(cmd.arg0, TT_DS41_L1_MHC_PARAMS_ADDR, 64u);
    const Ds41PfAttn p = *(const Ds41PfAttn *)TT_DS41_L1_MHC_PARAMS_ADDR;
    const Ds41AttnDesc a = *(const Ds41AttnDesc *)TT_DS41_L1_ATT_MISC_ADDR;
    const uint32_t t0 = wall_clock_lo();
    ds41_pf_attn_kv(a, p);
    const uint32_t t1 = wall_clock_lo();
    if (p.sel_dram != 0u) {
        ds41_pf_attn_sel(a, p);
    }
    ds41_pf_attn_core(a, p, Ds41PfAttnCore{p.qy_dram, p.woa_x_dram});
    const uint32_t t2 = wall_clock_lo();
    if (p.y_ag_dram != 0u) {
        ds41_pf_attn_out(a, p, Ds41PfAttnOut{p.woa_x_dram, p.oa_ag_dram, p.wob_x_dram, p.y_ag_dram});
    }
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = wall_clock_lo() - t0;
        st.stage_cycles[0] = t1 - t0;
        st.stage_cycles[1] = t2 - t1;
    }
}
#endif

#if defined(TT_DS41_TEST)
// D3-5b-4: ds41_pf_moe; arg0 = the Ds41PfMoe (channel 0), arg1 = the MoE misc block (Ds41MoeDesc + bias, 4 KB, channel 0).
[[gnu::noinline, gnu::optimize("Os")]] static void run_ds41_pf_moe_test(const BmCmd &cmd, volatile BmStatus &st) {
    ds41_root_load_mcast(cmd.arg1, TT_DS41_L1_ATT_MISC_ADDR, 4096u);
    ds41_root_load_mcast(cmd.arg0, TT_DS41_L1_MHC_PARAMS_ADDR, 64u);
    const Ds41PfMoe p = *(const Ds41PfMoe *)TT_DS41_L1_MHC_PARAMS_ADDR;
    const Ds41MoeDesc m = *(const Ds41MoeDesc *)TT_DS41_L1_ATT_MISC_ADDR;
    const uint32_t t0 = wall_clock_lo();
    ds41_pf_moe(m, (const float *)TT_DS41_L1_ATT_MISC_ADDR + TT_DS41_MOE_MISC_BIAS, p);
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = wall_clock_lo() - t0;
    }
}
#endif

#if defined(TT_DS41_TEST)
// D5-0: a scalar dot product with C independent chains (C outputs sharing one operand vector, as C keys against one query), built
// like the ops (-O2, -ffp-contract=off): its cycles per multiply-add say what interleaving outputs could gain (D5-3).
template <uint32_t C> [[gnu::noinline]] static void ds41_ilp_dot(const float *a, const float *b, uint32_t n, volatile float *out) {
    float acc[C];
    for (uint32_t c = 0u; c < C; ++c) {
        acc[c] = 0.0f;
    }
    for (uint32_t i = 0u; i < n; ++i) {
        const float x = a[i];
        for (uint32_t c = 0u; c < C; ++c) {
            acc[c] = acc[c] + x * b[c * n + i];
        }
    }
    for (uint32_t c = 0u; c < C; ++c) {
        out[c] = acc[c];
    }
}

// Root only: arg0 the repeats (default 16) of an n = 1,024 dot with 1, 2, 4, 8 chains -> stage_cycles[0..3]; total_cycles the
// multiply-adds a chain did (repeats x n). The operands sit in the root's selection scratch (36 KB of its 64 KB).
[[gnu::noinline, gnu::optimize("Os")]] static void run_ds41_ilp_test(const BmCmd &cmd, volatile BmStatus &st) {
    if (g_cfg.core_idx != 0u) {
        return;
    }
    constexpr uint32_t n = 1024u;
    float *a = (float *)TT_DS41_L1_ROOT_SCORES_ADDR;
    const float *b = a + n;
    for (uint32_t i = 0u; i < 9u * n; ++i) {
        a[i] = float((i * 37u) % 101u) * 0.01f - 0.5f;
    }
    volatile float *out = (volatile float *)(TT_DS41_L1_ROOT_SCORES_ADDR + 0xA000u);
    const uint32_t reps = cmd.arg0 ? cmd.arg0 : 16u;
    uint32_t t = wall_clock_lo();
    for (uint32_t r = 0u; r < reps; ++r) ds41_ilp_dot<1u>(a, b, n, out);
    st.stage_cycles[0] = wall_clock_lo() - t;
    t = wall_clock_lo();
    for (uint32_t r = 0u; r < reps; ++r) ds41_ilp_dot<2u>(a, b, n, out);
    st.stage_cycles[1] = wall_clock_lo() - t;
    t = wall_clock_lo();
    for (uint32_t r = 0u; r < reps; ++r) ds41_ilp_dot<4u>(a, b, n, out);
    st.stage_cycles[2] = wall_clock_lo() - t;
    t = wall_clock_lo();
    for (uint32_t r = 0u; r < reps; ++r) ds41_ilp_dot<8u>(a, b, n, out);
    st.stage_cycles[3] = wall_clock_lo() - t;
    st.total_cycles = reps * n;
    st.top1_logit[0] = out[0];
}
#endif

#if defined(TT_DS41_TEST)
// D3-5b-5a: ds41_pf_cold_test; arg0 = the Ds41PfColdTest (64 B, channel 0).
[[gnu::noinline, gnu::optimize("Os")]] static void run_ds41_pf_cold_test(const BmCmd &cmd, volatile BmStatus &st) {
    ds41_root_load_mcast(cmd.arg0, TT_DS41_L1_MHC_PARAMS_ADDR, 64u);
    const Ds41PfColdTest a = *(const Ds41PfColdTest *)TT_DS41_L1_MHC_PARAMS_ADDR;
    const uint32_t t0 = wall_clock_lo();
    ds41_pf_cold_test(a);
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = wall_clock_lo() - t0;
    }
}
#endif

#if defined(TT_DS41_TEST)
// D3-3 (a): helper h reads strips h, h + nh, ... (strip s on DRAM channel s & 7 at (s >> 3) * sb) through the two 160 KB staging slots
// and multiplies each by X_ACT (R rows); strip s's output goes to the root's SUB_BUF at s * (groups * out stride), for s < 224.
// batch_mtp's TT_BM_OP_BENCH_MVMUL with DeepSeek's slots: args as there (arg0 DRAM base, arg1 K, arg2 strips, arg3 format,
// arg4 strip bytes in DRAM); TT_BM_FLAG_BENCH_HIFI2 picks HiFi2 for BFP8 (BF16 is always HiFi2).
[[gnu::noinline, gnu::optimize("Os")]] static void run_ds41_bench_mvmul(const BmCmd &cmd, volatile BmStatus &st) {
    const uint32_t dram_base = cmd.arg0;
    const uint32_t cols = cmd.arg1;
    const uint32_t total_strips = cmd.arg2;
    const uint32_t wfmt = cmd.arg3;
    const uint32_t sb = cmd.arg4;
    const uint32_t rows = cmd.rows;
    const uint32_t k_tiles = cols / 16u;
    const bool row1 = (rows == 1u);
    const uint32_t ng = row1 ? 1u : ((rows + 7u) >> 3);
    const uint32_t x_gstride = row1 ? (cols * 2u) : (k_tiles * 256u);
    const uint32_t out_gstride = row1 ? 64u : 512u;
    if (sb > TT_DS41_W_SLOT_STRIDE) {
        if (g_cfg.core_idx == 0u) {
            st.bench_errors = 1u;
        }
        return;
    }

    ++g_round;
    if (g_cfg.core_idx == 0u) {
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, ng * x_gstride);
        round_barrier_all(g_cfg.num_helpers, g_round);
    } else if (!g_cfg.is_lead) {
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
        wait_round(g_round);
    } else {
        wait_round(g_round);
    }

    const uint32_t t0 = wall_clock_lo();
    ++g_round;
    const uint32_t seq = g_round;
    if (!g_cfg.is_lead) {
        const uint32_t h = g_cfg.helper_idx;
        const uint32_t nh = g_cfg.num_helpers;
        const uint32_t count = (total_strips > h) ? ((total_strips - 1u - h) / nh + 1u) : 0u;
        if (count > 0u) {
            mvmul_setup(wfmt, k_tiles, TT_BM_L1_X_ACT_ADDR, true, row1);
            for (uint32_t i = 0u; i < 2u && i < count; ++i) {
                const uint32_t s = h + i * nh;
                noc_read_async(g_cfg.dram_coord[s & 7u], dram_base + (s >> 3) * sb,
                               TT_DS41_L1_W_STAGE_ADDR + (i & 1u) * TT_DS41_W_SLOT_STRIDE, sb, i & 1u);
            }
            uint32_t wr_infl = 0u;
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t slot = i & 1u;
                noc_wait_id(NOC0_BASE, slot);
                const uint32_t stage = TT_DS41_L1_W_STAGE_ADDR + slot * TT_DS41_W_SLOT_STRIDE;
                const uint32_t out_l1 = TT_DS41_L1_SCRATCH_ADDR + (i & 7u) * (ng * out_gstride);
                if (wr_infl == 8u) {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    wr_infl = 0u;
                }
                uint32_t nc = 0u, na = 0u, nb = 0u;
                if (i + 2u < count) {
                    const uint32_t ns = h + (i + 2u) * nh;
                    nc = g_cfg.dram_coord[ns & 7u];
                    na = dram_base + (ns >> 3) * sb;
                    nb = sb;
                }
                if (wfmt == TT_Q38_WFMT_BF16 || (cmd.flags & TT_BM_FLAG_BENCH_HIFI2) != 0u) {
                    mvmul_strip_groups<true>(stage, TT_BM_L1_X_ACT_ADDR, x_gstride, out_l1, out_gstride, k_tiles, wfmt,
                                             rows, nc, na, nb, slot);
                } else {
                    mvmul_strip_groups<false>(stage, TT_BM_L1_X_ACT_ADDR, x_gstride, out_l1, out_gstride, k_tiles, wfmt,
                                              rows, nc, na, nb, slot);
                }
                const uint32_t s = h + i * nh;
                if (s < 224u) {
                    noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + s * (ng * out_gstride), out_l1,
                                    ng * out_gstride, ID_SYNC);
                    ++wr_infl;
                }
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (g_cfg.core_idx == 0u) {
        round_barrier_all(g_cfg.num_helpers, seq);
        st.total_cycles = wall_clock_lo() - t0;
    } else {
        wait_round(seq);
    }
}


// D3-3 (b): one mHC sub-block on synthetic data. arg0: hc_fn owner-major (ds41_mhc_owner_load); arg1: a channel-0 block
// [h 4 x 5120 F32][w 5120 F32][y 5120 F32][misc: base 24, scale 3, eps, hc_eps, pad 3, pre_in 4] (byte offsets 0, 81920,
// 102400, 122880); arg2: Sinkhorn iterations. Results on the root: X_ACT = normed pre-mix (BF16 [5120]), the parameter block at
// TT_DS41_L1_MHC_PSRC_ADDR, and the state after hc_post with y at SUB_BUF [4][5120] F32; status total_cycles = the mHC rounds.
[[gnu::noinline, gnu::optimize("Os")]] static void run_ds41_mhc_test(const BmCmd &cmd, volatile BmStatus &st) {
    constexpr uint32_t kW = 81920u, kY = 102400u, kMisc = 122880u;
    const uint32_t blk = cmd.arg1;
    const bool owner = ds41_mhc_is_owner();
    const uint32_t o = g_cfg.helper_idx;
    const uint32_t ch0 = g_cfg.dram_coord[0];
    if (owner) {
        for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
            noc_read_async(ch0, blk + (j * TT_DS41_DIM + o * TT_DS41_MHC_DIMS) * 4u, TT_DS41_L1_MHC_H_ADDR + j * 256u, 256u,
                           ID_SYNC);
        }
        noc_read_async(ch0, blk + kY + o * 256u, TT_DS41_L1_MHC_Y_ADDR, 256u, ID_SYNC);
        noc_read_async(ch0, blk + kMisc + 32u * 4u, TT_DS41_L1_MHC_PRE_ADDR, 16u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        ds41_mhc_owner_load(cmd.arg0, blk + kW);
    } else if (g_cfg.core_idx == 0u) {
        noc_read_async(ch0, blk + kMisc, TT_DS41_L1_MHC_MISC_ADDR, 128u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
    }
    const uint32_t t0 = wall_clock_lo();
    ds41_mhc_pre(cmd.arg2);
    ++g_round;
    const uint32_t seq = g_round;
    if (owner) {
        ds41_mhc_post_owner(TT_DS41_L1_MHC_Y_ADDR);
        for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
            noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + (j * TT_DS41_DIM + o * TT_DS41_MHC_DIMS) * 4u,
                            TT_DS41_L1_MHC_H_ADDR + j * 256u, 256u, ID_SYNC);
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        round_contribute(0u, 0u, 0u, o, seq);
        wait_round(seq);
    } else if (g_cfg.core_idx == 0u) {
        round_collect(TT_DS41_MHC_OWNERS, seq);
        st.total_cycles = wall_clock_lo() - t0;
        round_release(seq);
    } else {
        wait_round(seq);
    }
}


// D3-3 (c, d): one layer's attention on synthetic weights. arg0: the misc block on DRAM channel 0 (16 KB: Ds41AttnDesc, then the
// norm weights, the 64 sinks, the cos / sin tables, eps; TT_DS41_ATT_MISC_*). The host wrote the normed input (BF16 [5120]) into
// the root's X_ACT and the earlier rows into the ring and caches. Results: y in the root's SUB_BUF ([chip][80][16] FP32), the heads'
// outputs at TT_DS41_L1_ATT_HEADS_DBG_ADDR, the selection at TT_DS41_L1_ATT_TOPK_ADDR, the new rows in the ring and caches.
[[gnu::noinline, gnu::optimize("Os")]] static void run_ds41_attn_win_test(const BmCmd &cmd, volatile BmStatus &st) {
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        noc_read_async(g_cfg.dram_coord[0], cmd.arg0, TT_DS41_L1_ATT_MISC_ADDR, 16384u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, TT_DS41_DIM * 2u);
        mcast_all_src_dst(TT_DS41_L1_ATT_MISC_ADDR, TT_DS41_L1_ATT_MISC_ADDR, 16384u);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    const Ds41AttnDesc desc = *(const Ds41AttnDesc *)TT_DS41_L1_ATT_MISC_ADDR;
    const uint32_t t0 = wall_clock_lo();
    ds41_attn_layer(desc);
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = wall_clock_lo() - t0;
    }
}


// D3-3 (e): one MoE sub-block on synthetic weights. arg0: the misc block on DRAM channel 0 (Ds41MoeDesc, then the router bias
// [384]); the host wrote the normed input (BF16 [5120]) into the root's X_ACT. Results: y in the root's SUB_BUF ([chip][80][16]
// FP32) and the picks at TT_DS41_L1_MOE_PICKS_ADDR.
[[gnu::noinline, gnu::optimize("Os")]] static void run_ds41_moe_test(const BmCmd &cmd, volatile BmStatus &st) {
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        noc_read_async(g_cfg.dram_coord[0], cmd.arg0, TT_DS41_L1_ATT_MISC_ADDR, 4096u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, TT_DS41_DIM * 2u);
        mcast_all_src_dst(TT_DS41_L1_ATT_MISC_ADDR, TT_DS41_L1_ATT_MISC_ADDR, 4096u);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    const Ds41MoeDesc desc = *(const Ds41MoeDesc *)TT_DS41_L1_ATT_MISC_ADDR;
    const uint32_t t0 = wall_clock_lo();
    ds41_moe_layer(desc, (const float *)TT_DS41_L1_ATT_MISC_ADDR + TT_DS41_MOE_MISC_BIAS);
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = wall_clock_lo() - t0;
    }
}


// D3-3 (f, g): arg0 the misc block (Ds41TailDesc) on channel 0; arg1 0 = the Engram add (X_ACT = the gathered rows, BF16 [6144]),
// 1 = the collapse + head; arg2 a channel-0 block [h 4 x 5120 F32][pre 4 F32] the owners start from. Results: Engram: the owners'
// new h at the root's SUB_BUF + 0x20000 ([4][5120] F32) and the gates at TT_DS41_L1_MHC_PSRC_ADDR; head: this chip's logits at
// TT_DS41_L1_HEAD_LOGITS_ADDR and the token / logit in the status.
[[gnu::noinline, gnu::optimize("Os")]] static void run_ds41_tail_test(const BmCmd &cmd, volatile BmStatus &st) {
    const bool owner = ds41_mhc_is_owner();
    const uint32_t o = g_cfg.helper_idx;
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        noc_read_async(g_cfg.dram_coord[0], cmd.arg0, TT_DS41_L1_ATT_MISC_ADDR, 64u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, TT_DS41_ENGRAM_IN * 2u);
        mcast_all_src_dst(TT_DS41_L1_ATT_MISC_ADDR, TT_DS41_L1_ATT_MISC_ADDR, 64u);
        round_release(g_round);
    } else {
        if (owner) {
            for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
                noc_read_async(g_cfg.dram_coord[0], cmd.arg2 + (j * TT_DS41_DIM + o * TT_DS41_MHC_DIMS) * 4u,
                               TT_DS41_L1_MHC_H_ADDR + j * 256u, 256u, ID_SYNC);
            }
            noc_read_async(g_cfg.dram_coord[0], cmd.arg2 + TT_DS41_HC * TT_DS41_DIM * 4u, TT_DS41_L1_MHC_PRE_ADDR, 16u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        wait_round(g_round);
    }
    const Ds41TailDesc desc = *(const Ds41TailDesc *)TT_DS41_L1_ATT_MISC_ADDR;
    const uint32_t t0 = wall_clock_lo();
    if (cmd.arg1 == 0u) {
        ds41_engram(desc);
        ++g_round;
        const uint32_t seq = g_round;
        if (owner) {
            for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
                noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + 0x20000u + (j * TT_DS41_DIM + o * TT_DS41_MHC_DIMS) * 4u,
                                TT_DS41_L1_MHC_H_ADDR + j * 256u, 256u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            round_contribute(0u, 0u, 0u, o, seq);
            wait_round(seq);
        } else if (g_cfg.core_idx == 0u) {
            round_collect(TT_DS41_MHC_OWNERS, seq);
            round_release(seq);
        } else {
            wait_round(seq);
        }
    } else {
        float best = 0.0f;
        const uint32_t tok = ds41_head(desc, best);
        if (g_cfg.core_idx == 0u) {
            st.top1_tok[0] = int32_t(tok);
            st.top1_logit[0] = best;
        }
    }
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = wall_clock_lo() - t0;
    }
}
#endif

#if !defined(TT_DS41_TEST)
// Phase S3: 112-helper PCIe DMA expert swap (0.16 ms/expert vs 11 ms BAR4 WC write_dram!).
[[gnu::noinline, gnu::optimize("Os")]] static void ds41_warm_swap(const BmCmd &cmd, volatile BmStatus &st) {
    const bool helper = !g_cfg.is_lead;
    const bool root = g_cfg.core_idx == 0u;
    const uint32_t n_ops = cmd.arg1;
    if (n_ops == 0u || n_ops > 16u) return;
    const uint32_t t0 = wall_clock_lo();
    ++g_round;
    if (root) {
        noc_read_async(g_cfg.dram_coord[0], cmd.arg0, TT_BM_L1_SUB_BUF_ADDR, n_ops * sizeof(Ds41WarmSwapOp), ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_SUB_BUF_ADDR, n_ops * sizeof(Ds41WarmSwapOp));
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    ++g_round;
    const uint32_t seq = g_round;
    if (helper) {
        const auto *ops = (const Ds41WarmSwapOp *)TT_BM_L1_SUB_BUF_ADDR;
        const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
        const uint32_t total = n_ops * 152u;
        const uint32_t cnt = (total > h) ? ((total - 1u - h) / nh + 1u) : 0u;
        auto task_params = [&](uint32_t task, uint64_t &src_iova, uint32_t &dst_ch, uint32_t &dst_addr, uint32_t &bytes) {
            const uint32_t k = task / 152u, s = task % 152u;
            const Ds41WarmSwapOp &op = ops[k];
            const uint64_t hbase = (uint64_t(op.host_hi) << 32) | op.host_lo;
            if (s < 72u) {
                const uint32_t ch = s & 7u, sl = s >> 3;
                src_iova = hbase + uint64_t(ch * 9u + sl) * op.gu_sb;
                dst_ch = ch;
                dst_addr = op.gu_dram + (op.q * 9u + sl) * op.gu_sb;
                bytes = op.gu_sb;
            } else {
                const uint32_t ds = s - 72u, ch = ds & 7u, sl = ds >> 3;
                src_iova = hbase + 72ull * op.gu_sb + uint64_t(ch * 10u + sl) * op.dn_sb;
                dst_ch = ch;
                dst_addr = op.dn_dram + (op.q * 10u + sl) * op.dn_sb;
                bytes = op.dn_sb;
            }
        };
        for (uint32_t i = 0u; i < 2u && i < cnt; ++i) {
            uint64_t si; uint32_t ch, da, nb;
            task_params(h + i * nh, si, ch, da, nb);
            noc_read_pcie_async(si, TT_DS41_L1_W_STAGE_ADDR + (i & 1u) * TT_DS41_W_SLOT_STRIDE, nb, i & 1u);
        }
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t slot = i & 1u;
            noc_wait_id(NOC0_BASE, slot);
            uint64_t si; uint32_t ch, da, nb;
            task_params(h + i * nh, si, ch, da, nb);
            noc_write_async(g_cfg.dram_coord[ch], da, TT_DS41_L1_W_STAGE_ADDR + slot * TT_DS41_W_SLOT_STRIDE, nb, ID_SYNC);
            if (i + 2u < cnt) {
                noc_wait_id(NOC0_BASE, ID_SYNC);
                uint64_t nsi; uint32_t nch, nda, nnb;
                task_params(h + (i + 2u) * nh, nsi, nch, nda, nnb);
                noc_read_pcie_async(nsi, TT_DS41_L1_W_STAGE_ADDR + slot * TT_DS41_W_SLOT_STRIDE, nnb, slot);
            }
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (root) {
        round_barrier_all(g_cfg.num_helpers, seq);
        st.total_cycles = wall_clock_lo() - t0;
    } else {
        wait_round(seq);
    }
}
#endif

[[gnu::optimize("Os")]] static void ds41_dispatch_cmd(const BmCmd &cmd, volatile BmStatus &st) {
    g_bm_hifi2 = false;
    g_trace_on = (cmd.flags & TT_BM_FLAG_TRACE) != 0u;
    if (g_trace_on) {
        bm_trace_reset();
    }
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = 0u;
        st.bench_errors = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            st.stage_cycles[i] = 0u;
        }
    }
    // D5-0: the profile (never with the trace: both use the trace ring's L1)
    ds41_prof_begin((cmd.flags & TT_DS41_CMD_PROF) != 0u && !g_trace_on &&
                    (cmd.op == TT_DS41_OP_FORWARD || cmd.op == TT_DS41_OP_FORWARD_PF || cmd.op == TT_DS41_OP_FORWARD_VERIFY));
    if (cmd.op == TT_DS41_OP_PING) {
        ++g_round;
        if (!g_cfg.is_lead) {
            round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
            wait_round(g_round);
        } else if (g_cfg.core_idx == 0u) {
            round_barrier_all(g_cfg.num_helpers, g_round);
            st.top1_tok[0] = int32_t(g_cfg.num_helpers);
        } else {
            wait_round(g_round);
        }
    } else if (cmd.op == TT_DS41_OP_FORWARD) {
        ds41_forward(cmd, st);
    } else if (cmd.op == TT_DS41_OP_FORWARD_PF) {
        ds41_forward_pf(cmd, st);
    }
#if !defined(TT_DS41_TEST)
    else if (cmd.op == TT_DS41_OP_FORWARD_VERIFY) {
        ds41_forward_verify(cmd, st);
    } else if (cmd.op == TT_DS41_OP_ROLLBACK) {
        ds41_rollback(cmd, st);
    } else if (cmd.op == TT_DS41_OP_DSPARK_SEED) {
        ds41_dspark_seed(cmd, st);
    } else if (cmd.op == TT_DS41_OP_DSPARK_DRAFT) {
        ds41_dspark_draft(cmd, st);
    } else if (cmd.op == TT_DS41_OP_WARM_SWAP) {
        ds41_warm_swap(cmd, st);
    }
#endif
#if defined(TT_DS41_TEST)
    else if (cmd.op == TT_DS41_OP_BENCH_MVMUL) {
        run_ds41_bench_mvmul(cmd, st);
    }
    else if (cmd.op == TT_DS41_OP_MHC_TEST) {
        run_ds41_mhc_test(cmd, st);
    }
    else if (cmd.op == TT_DS41_OP_ATTN_WIN_TEST) {
        run_ds41_attn_win_test(cmd, st);
    }
    else if (cmd.op == TT_DS41_OP_MOE_TEST) {
        run_ds41_moe_test(cmd, st);
    }
    else if (cmd.op == TT_DS41_OP_TAIL_TEST) {
        run_ds41_tail_test(cmd, st);
    }
    else if (cmd.op == TT_DS41_OP_PF_MM_TEST) {
        run_ds41_pf_mm_test(cmd, st);
    }
    else if (cmd.op == TT_DS41_OP_PF_MHC_TEST) {
        run_ds41_pf_mhc_test(cmd, st);
    }
    else if (cmd.op == TT_DS41_OP_PF_KV_TEST) {
        run_ds41_pf_kv_test(cmd, st);
    }
    else if (cmd.op == TT_DS41_OP_PF_ATTN_TEST) {
        run_ds41_pf_attn_test(cmd, st);
    }
    else if (cmd.op == TT_DS41_OP_PF_MOE_TEST) {
        run_ds41_pf_moe_test(cmd, st);
    }
    else if (cmd.op == TT_DS41_OP_PF_COLD_TEST) {
        run_ds41_pf_cold_test(cmd, st);
    }
    else if (cmd.op == TT_DS41_OP_ILP_TEST) {
        run_ds41_ilp_test(cmd, st);
    }
    else if (cmd.op == TT_DS41_OP_SFPU_IQ_TEST) {
        run_ds41_sfpu_iq_test(cmd, st);
    }
#endif
    ds41_prof_end();
    if (g_trace_on) {
        bm_trace_flush();
    }
}

} // namespace ds41bm

extern "C" [[gnu::optimize("Os")]] void brisc_main() {
    using namespace q38bm;
    using namespace ds41bm;
    const auto *src = (const volatile uint32_t *)TT_BM_L1_CONFIG_ADDR;
    auto *dst = (uint32_t *)&g_cfg;
    for (uint32_t i = 0u; i < sizeof(BmConfig) / 4u; ++i) {
        dst[i] = src[i];
    }
    g_round = 0u;
    g_eth_seq = 0u;
    g_pcie_round = 0u;
    g_last_eth_base = 0u;
    g_last_eth_stride = 0u;
    g_trace_on = false;
    g_trace_idx = 0u;
#if TT_BM_ENABLE_HOST_PULL
    g_p2p_cycles = 0u;
#endif
#if TT_BM_ENABLE_PULL_STRESS
    g_p2p_pull_stress = false;
    g_stress_off = 0u;
#endif

    bm_hw_init();

    ++g_round;
    if (!g_cfg.is_lead) {
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
        wait_round(g_round);
    } else if (g_cfg.core_idx == 0u) {
        round_barrier_all(g_cfg.num_helpers, g_round);
    } else {
        wait_round(g_round);
    }

    volatile BmCmd &cmd_l1 = *(volatile BmCmd *)TT_BM_L1_CMD_ADDR;
    volatile BmStatus &st_l1 = *(volatile BmStatus *)TT_BM_L1_STATUS_ADDR;
    if (g_cfg.core_idx == 0u) {
        FENCE();
        st_l1.done_seq = 0xB007B472u;
        FENCE();
    }

    uint32_t seen_seq = 0u;
    for (;;) {
        ++g_round;
        if (g_cfg.core_idx == 0u) {
            for (;;) {
                FENCE();
                const uint32_t seq = cmd_l1.seq;
                if (seq != seen_seq) {
                    break;
                }
            }
            mcast_all_src_dst(TT_BM_L1_CMD_ADDR, TT_BM_L1_CMD_ADDR, sizeof(BmCmd));
            round_release(g_round);
        } else {
            wait_round(g_round);
        }

        BmCmd cmd{};
        const auto *cs = (const volatile uint32_t *)TT_BM_L1_CMD_ADDR;
        auto *cd = (uint32_t *)&cmd;
        for (uint32_t i = 0u; i < sizeof(BmCmd) / 4u; ++i) {
            cd[i] = cs[i];
        }
        seen_seq = cmd.seq;

        if (cmd.op == TT_BM_OP_STOP) {
            if (g_cfg.core_idx == 0u) {
                FENCE();
                st_l1.done_seq = TT_BM_OP_STOP;
                FENCE();
            }
            for (;;) {
            }
        }
        if (cmd.op == TT_UNI_OP_SWITCH_IMAGE) {
            ++g_round;
            if (g_cfg.core_idx == 0u) {
                *(volatile uint32_t *)TT_UNI_SWITCH_BARR_ADDR = 0u;
                mcast_all_src_dst(TT_UNI_SWITCH_DESC_ADDR, TT_UNI_SWITCH_DESC_ADDR, sizeof(UniSwitchDesc));
                round_release(g_round);
                while (PHYS_RD32(NOC0_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
                }
                noc_wait_wr_sent(NOC0_BASE, ID_CAST);
                if (g_cfg.is_silicon) {
                    while (PHYS_RD32(NOC1_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
                    }
                    noc_wait_wr_sent(NOC1_BASE, ID_CAST);
                }
            } else {
                wait_round(g_round);
            }
            noc_wait_wr_sent(NOC0_BASE, ID_SEQ);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            if (g_cfg.is_silicon) {
                noc_wait_wr_sent(NOC1_BASE, ID_SEQ);
                noc_wait_id(NOC1_BASE, ID_SYNC);
            }
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
            using StubFn = void (*)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
            ((StubFn)TT_UNI_SWITCH_STUB_ADDR)(g_cfg.core_idx == 0u ? 1u : 0u, g_cfg.root_noc0, g_cfg.dram_coord[0],
                                              g_cfg.mcast_rect[0], g_cfg.mcast_rect[1], g_cfg.num_cores);
        }

        ds41_dispatch_cmd(cmd, st_l1);
        if (g_cfg.core_idx == 0u) {
            FENCE_L1();
            st_l1.done_seq = seen_seq;
            FENCE();
        }
    }
}
