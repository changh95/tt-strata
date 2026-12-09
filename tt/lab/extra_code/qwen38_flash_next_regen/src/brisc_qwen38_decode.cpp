// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dedicated Track 1 B=1 Decode Firmware (`_out/brisc_qwen38_decode.inc`):
// 8 leads + 112 helpers/chip, PCIe P2P lean rounds, nearest-endpoint DRAM,
// L1-resident GDN state, and per-core TT_LAB_TRACE=1.
#include "qwen38_dec_cache.h"
#include "qwen38_switch_fw.h"

extern "C" void *memset(void *dst, int v, size_t n) {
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

extern "C" void *memcpy(void *dst, const void *src, size_t n) {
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

namespace q38dec {

static constexpr uint32_t kLayersBytes = TT_Q38_TOTAL_LAYERS * sizeof(DecLayerDesc);
static constexpr uint32_t kGlobalOff = (kLayersBytes + 63u) & ~63u;
static constexpr uint32_t kPleOff = (kGlobalOff + sizeof(DecGlobalDesc) + 63u) & ~63u;
static_assert(kPleOff + sizeof(DecPleDesc) <= 0x6000u);

static inline void preload_gr_hc_norms() {
    if (!g_cfg.is_lead || g_cfg.num_leads < 8u) {
        return;
    }
    const uint32_t s = g_cfg.core_idx & 3u;
    const uint32_t half = g_cfg.core_idx >> 2;
    const auto *layers = (const DecLayerDesc *)TT_DEC_L1_LAYERS_ADDR;
    const auto &gd = *(const DecGlobalDesc *)(TT_DEC_L1_LAYERS_ADDR + kGlobalOff);
    uint32_t inflight = 0u;
    for (uint32_t l = 0u; l < TT_Q38_LAYERS; ++l) {
        if (layers[l].attn_gr.hc_norm_addr != 0u) {
            noc_read_async(g_cfg.dram_coord[s], layers[l].attn_gr.hc_norm_addr + half * 2560u,
                           TT_DEC_L1_GDN_CONV_ADDR + (l * 2u) * 2560u, 2560u, ID_SYNC);
            if (++inflight == 8u) {
                noc_wait_id(NOC0_BASE, ID_SYNC);
                inflight = 0u;
            }
        }
        if (layers[l].mlp_gr.hc_norm_addr != 0u) {
            noc_read_async(g_cfg.dram_coord[s], layers[l].mlp_gr.hc_norm_addr + half * 2560u,
                           TT_DEC_L1_GDN_CONV_ADDR + (l * 2u + 1u) * 2560u, 2560u, ID_SYNC);
            if (++inflight == 8u) {
                noc_wait_id(NOC0_BASE, ID_SYNC);
                inflight = 0u;
            }
        }
    }
    if (gd.term_gr.hc_norm_addr != 0u) {
        noc_read_async(g_cfg.dram_coord[s], gd.term_gr.hc_norm_addr + half * 2560u,
                       TT_DEC_L1_GDN_CONV_ADDR + 96u * 2560u, 2560u, ID_SYNC);
    }
    noc_wait_id(NOC0_BASE, ID_SYNC);
    FENCE();
}

static inline void preload_gdn_conv_w() {
    if (g_cfg.is_lead || g_cfg.num_helpers < 112u) {
        return;
    }
    const uint32_t h = g_cfg.helper_idx;
    const uint32_t nh = g_cfg.num_helpers;
    const uint32_t conv_cnt = (h < 160u) ? ((159u - h) / nh + 1u) : 0u;
    if (conv_cnt == 0u) {
        return;
    }
    const auto *layers = (const DecLayerDesc *)TT_DEC_L1_LAYERS_ADDR;
    uint32_t inflight = 0u;
    for (uint32_t l = 0u; l < TT_Q38_LAYERS; ++l) {
        if (!layers[l].is_qsa && layers[l].gdn_conv_w_addr != 0u && layers[l].sub_idx < 36u) {
            for (uint32_t i = 0u; i < conv_cnt; ++i) {
                const uint32_t s = h + i * nh;
                noc_read_async(g_cfg.dram_coord[s & 7u], layers[l].gdn_conv_w_addr + (s >> 3) * 128u,
                               TT_DEC_L1_GDN_PARAMS_ADDR + (layers[l].sub_idx * 2u + i) * 128u, 128u, ID_SYNC);
                if (++inflight == 8u) {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    inflight = 0u;
                }
            }
        }
    }
    noc_wait_id(NOC0_BASE, ID_SYNC);
    FENCE();
}

static inline void load_descriptors_from_dram() {
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        if (g_cfg.layers_dram_addr != 0u) {
            noc_read_sync(g_cfg.dram_coord[0], g_cfg.layers_dram_addr, TT_DEC_L1_LAYERS_ADDR,
                          (kLayersBytes + 63u) & ~63u);
        }
        if (g_cfg.global_dram_addr != 0u) {
            noc_read_sync(g_cfg.dram_coord[0], g_cfg.global_dram_addr, TT_DEC_L1_LAYERS_ADDR + kGlobalOff,
                          (sizeof(DecGlobalDesc) + 63u) & ~63u);
        }
        if (g_cfg.ple_dram_addr != 0u) {
            noc_read_sync(g_cfg.dram_coord[0], g_cfg.ple_dram_addr, TT_DEC_L1_LAYERS_ADDR + kPleOff,
                          (sizeof(DecPleDesc) + 63u) & ~63u);
        }
        mcast_all_src_dst(TT_DEC_L1_LAYERS_ADDR, TT_DEC_L1_LAYERS_ADDR, (kPleOff + sizeof(DecPleDesc) + 63u) & ~63u);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    preload_gr_hc_norms();
    preload_gdn_conv_w();
}

// Step 1 Micro-Gate A: 4-chip PCIe P2P lean round benchmark + bit-exact payload verifier.
// arg0 = contributors per chip (<= num_helpers), arg1 = piece_bytes (multiple of 16),
// arg2 = repeats, arg3 = verify_payload (0/1).
[[gnu::noinline]] static void run_bench_round(const DecCmd &cmd, volatile DecStatus &st) {
    const uint32_t contribs = (cmd.arg0 <= g_cfg.num_helpers) ? cmd.arg0 : g_cfg.num_helpers;
    const uint32_t piece = cmd.arg1;
    const uint32_t repeats = cmd.arg2 ? cmd.arg2 : 1u;
    const uint32_t verify = cmd.arg3;
    const uint32_t slice = contribs * piece;
    uint32_t errors = 0u;

    // Align all cores before starting timer.
    ++g_round;
    if (!g_cfg.is_lead) {
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
        wait_round(g_round);
    } else if (g_cfg.core_idx == 0u) {
        round_gather_equal(g_cfg.num_helpers, TT_DEC_L1_SUB_BUF_ADDR, 0u, g_round);
    } else {
        wait_round(g_round);
    }

    const uint32_t t0 = wall_clock_lo();
    for (uint32_t r = 0u; r < repeats; ++r) {
        ++g_round;
        const uint32_t seq = g_round;
        if (!g_cfg.is_lead) {
            if (g_cfg.helper_idx < contribs) {
                const uint32_t src = TT_DEC_L1_SCRATCH_ADDR;
                if (verify) {
                    auto *p = (uint32_t *)src;
                    const uint32_t base_v = (seq * 1315423911u) ^ (g_cfg.chip_idx << 20) ^ (g_cfg.helper_idx << 8);
                    for (uint32_t w = 0u; w < piece / 4u; ++w) {
                        p[w] = base_v + w;
                    }
                }
                round_contribute(src, TT_DEC_L1_ROUND_STAGE_ADDR + g_cfg.helper_idx * piece, piece, g_cfg.helper_idx,
                                 seq);
            }
            wait_round(seq);
        } else if (g_cfg.core_idx == 0u) {
            round_gather_equal(contribs, TT_DEC_L1_EXTRA_ADDR, slice, seq);
            if (verify) {
                wait_round(seq);
                const auto *rx = (const uint32_t *)TT_DEC_L1_EXTRA_ADDR;
                for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
                    for (uint32_t h = 0u; h < contribs; ++h) {
                        const uint32_t base_v = (seq * 1315423911u) ^ (c << 20) ^ (h << 8);
                        const uint32_t off = (c * slice + h * piece) / 4u;
                        for (uint32_t w = 0u; w < piece / 4u; ++w) {
                            if (rx[off + w] != base_v + w) {
                                ++errors;
                            }
                        }
                    }
                }
            }
        } else {
            wait_round(seq);
        }
    }
    const uint32_t elapsed = wall_clock_lo() - t0;
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = elapsed;
        st.bench_errors = errors;
    }
}

// Step 1 Micro-Gate B: Nearest-endpoint BFP8-LoFi / BFP4-LoFi matvec BW + bit-exact check.
// arg0 = dram_addr, arg1 = cols, arg2 = total_strips, arg3 = wfmt, arg4 = strip_bytes.
// Input BF16 vector [cols] is pre-loaded in root's TT_DEC_L1_X_ACT_ADDR; FP32 output gathered to root's EXTRA_ADDR.
[[gnu::noinline]] static void run_bench_dram_matvec(const DecCmd &cmd, volatile DecStatus &st) {
    const uint32_t dram_base = cmd.arg0;
    const uint32_t cols = cmd.arg1;
    const uint32_t total_strips = cmd.arg2;
    const uint32_t wfmt = cmd.arg3;
    const uint32_t sb = cmd.arg4;
    const uint32_t k_tiles = cols / 16u;

    // Broadcast input X [cols BF16] and synchronize all 4 chips before starting timer!
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        mcast_all_src_dst(TT_DEC_L1_X_ACT_ADDR, TT_DEC_L1_X_ACT_ADDR, cols * 2u);
        round_gather_equal(g_cfg.num_helpers, TT_DEC_L1_SUB_BUF_ADDR, 0u, g_round);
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
            mvmul_setup_row1(wfmt, k_tiles, TT_DEC_L1_X_ACT_ADDR, true);
            for (uint32_t i = 0u; i < 2u && i < count; ++i) {
                const uint32_t s = h + i * nh;
                const uint32_t ch = s & 7u;
                const uint32_t slot = i & 1u;
                noc_read_async(g_cfg.dram_coord[ch], dram_base + (s >> 3) * sb,
                               TT_DEC_L1_W_STAGE_ADDR + slot * TT_DEC_W_SLOT_STRIDE, sb, slot);
            }
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t slot = i & 1u;
                noc_wait_id(NOC0_BASE, slot);
                const uint32_t stage = TT_DEC_L1_W_STAGE_ADDR + slot * TT_DEC_W_SLOT_STRIDE;
                const uint32_t out_l1 = TT_DEC_L1_SCRATCH_ADDR + (i & 15u) * 64u;
                uint32_t nc = 0u, na = 0u, nb = 0u;
                if (i + 2u < count) {
                    const uint32_t ns = h + (i + 2u) * nh;
                    nc = g_cfg.dram_coord[ns & 7u];
                    na = dram_base + (ns >> 3) * sb;
                    nb = sb;
                }
                if (wfmt == TT_Q38_WFMT_BF16) {
                    mvmul_strip_row1<true>(stage, out_l1, k_tiles, wfmt, nc, na, nb, slot);
                } else {
                    mvmul_strip_row1<false>(stage, out_l1, k_tiles, wfmt, nc, na, nb, slot);
                }
                const uint32_t s = h + i * nh;
                if (s < 4096u) {
                    noc_write_async(g_cfg.root_noc0, TT_DEC_L1_EXTRA_ADDR + s * 64u, out_l1, 64u, ID_SYNC);
                }
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (g_cfg.core_idx == 0u) {
        round_gather_equal(g_cfg.num_helpers, TT_DEC_L1_SUB_BUF_ADDR, 0u, seq);
        st.total_cycles = wall_clock_lo() - t0;
    } else {
        wait_round(seq);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_load_state_from_dram(const DecLayerDesc *layers,
                                                                            const DecPleDesc &ple, uint32_t max_l) {
    if (!g_cfg.is_lead) {
        const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
        const uint32_t max_c = (159u / nh) + 1u;
        uint32_t infl = 0u;
        for (uint32_t l = 0u; l < max_l; ++l) {
            const DecLayerDesc &ld = layers[l];
            if (ld.is_qsa)
                continue;
            const uint32_t first_gs = ld.sub_idx * TT_Q38_GDN_SLICES;
            for (uint32_t sl = 0u; sl < TT_Q38_GDN_SLICES; ++sl) {
                const uint32_t gs = first_gs + sl;
                if ((gs % nh) != h)
                    continue;
                const uint32_t slot = gs / nh;
                if (slot < 31u) {
                    const uint32_t vh = sl >> 3, cb = sl & 7u;
                    noc_read_async(g_cfg.dram_coord[cb], ld.state_addr + vh * 8192u,
                                   TT_DEC_L1_GDN_STATE_ADDR + slot * 8192u, 8192u, ID_SYNC);
                    if (++infl == 8u) {
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                        infl = 0u;
                    }
                }
            }
            if (ld.aux_state_addr != 0u && max_c <= 2u) {
                noc_wait_id(NOC0_BASE, ID_SYNC);
                infl = 0u;
                for (uint32_t i = 0u; h + i * nh < 160u; ++i) {
                    const uint32_t s = h + i * nh;
                    const uint32_t tmp = TT_DEC_L1_SCRATCH_ADDR;
                    noc_read_sync(g_cfg.dram_coord[s & 7u], ld.aux_state_addr + (s >> 3) * 192u, tmp, 192u);
                    // Transpose Track 3 [3 taps][16 ch] -> Track 1 [16 ch][3 taps]!
                    const auto *src = (const float *)tmp;
                    auto *dst = (float *)(TT_DEC_L1_GDN_CONV_ADDR + (ld.sub_idx * max_c + i) * 192u);
                    for (uint32_t ch_i = 0u; ch_i < 16u; ++ch_i) {
                        dst[ch_i * 3u + 0u] = src[0u * 16u + ch_i];
                        dst[ch_i * 3u + 1u] = src[1u * 16u + ch_i];
                        dst[ch_i * 3u + 2u] = src[2u * 16u + ch_i];
                    }
                }
            }
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
    } else {
        if (ple.enabled && ple.conv_hist_addr != 0u) {
            if (g_cfg.num_leads >= 4u) {
                if (g_cfg.core_idx < 4u) {
                    noc_read_sync(g_cfg.dram_coord[g_cfg.core_idx], ple.conv_hist_addr, TT_DEC_L1_EXTRA_ADDR, 46080u);
                }
            } else if (g_cfg.core_idx == 0u) {
                for (uint32_t s = 0u; s < 4u; ++s) {
                    noc_read_sync(g_cfg.dram_coord[s], ple.conv_hist_addr, TT_DEC_L1_EXTRA_ADDR + s * 46080u, 46080u);
                }
            }
        }
        if (g_cfg.core_idx == 0u && g_cfg.num_leads >= 4u) {
            for (uint32_t l = 0u; l < max_l; ++l) {
                const DecLayerDesc &ld = layers[l];
                if (ld.is_qsa && ld.aux_state_addr != 0u && ld.sub_idx < 12u) {
                    noc_read_sync(g_cfg.dram_coord[0], ld.aux_state_addr, qsa_l1_tail_addr(ld.sub_idx),
                                  sizeof(DecQsaTail));
                }
            }
        }
    }
    ++g_round;
    if (!g_cfg.is_lead) {
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
        wait_round(g_round);
    } else if (g_cfg.core_idx == 0u) {
        round_collect(g_cfg.num_helpers, g_round);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
}

static void dispatch_cmd(const DecCmd &cmd, volatile DecStatus &st) {
    g_dec_hifi2 = (cmd.flags & TT_DEC_FLAG_HIFI2) != 0u;
    g_trace_on = (cmd.flags & TT_DEC_FLAG_TRACE) != 0u;
    if (g_trace_on) {
        dec_trace_reset();
    }
    if (cmd.flags & TT_DEC_FLAG_RELOAD_DESC) {
        load_descriptors_from_dram();
    }
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = 0u;
        st.bench_errors = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            st.stage_cycles[i] = 0u;
        }
    }
    if (cmd.op == TT_DEC_OP_PING) {
        ++g_round;
        if (!g_cfg.is_lead) {
            round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
            wait_round(g_round);
        } else if (g_cfg.core_idx == 0u) {
            round_gather_equal(g_cfg.num_helpers, TT_DEC_L1_SUB_BUF_ADDR, 0u, g_round);
            st.top1_tok = int32_t(g_cfg.num_helpers);
        } else {
            wait_round(g_round);
        }
    } else if (cmd.op == TT_DEC_OP_BENCH_ROUND) {
        run_bench_round(cmd, st);
    } else if (cmd.op == TT_DEC_OP_BENCH_DRAM) {
        run_bench_dram_matvec(cmd, st);
    } else if (cmd.op == TT_DEC_OP_GR_TEST) {
        // Test 1: init H_res[0..3] from X_ACT (multicast by root), run GR Read #1 (do_write=false),
        // then run GR Write + GR Read #2 (do_write=true, using GR #1's X_ACT as sublayer output and GR #1's inject)!
        ++g_round;
        if (g_cfg.core_idx == 0u) {
            mcast_all_src_dst(TT_DEC_L1_X_ACT_ADDR, TT_DEC_L1_X_ACT_ADDR, TT_Q38_DIM * 2u);
            round_release(g_round);
        } else {
            wait_round(g_round);
        }
        gr_init_hres_from_bf16(TT_DEC_L1_X_ACT_ADDR);
        const DecLayerDesc &ld = ((const DecLayerDesc *)TT_DEC_L1_LAYERS_ADDR)[cmd.layer_start];
        const float zero_inj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t t0 = wall_clock_lo();
        run_gr_step(ld.attn_gr, false, zero_inj, []() {});
        float inj1[4];
        const auto *inj_p = (const float *)(TT_DEC_L1_GR_CTRL_ADDR + 20u * 32u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            inj1[s] = inj_p[s];
        }
        if (cmd.arg0 != 0u) {
            // Optional second fused Write+Read step using mlp_gr!
            run_gr_step(ld.mlp_gr, true, inj1, []() {});
        }
        if (g_cfg.core_idx == 0u) {
            st.total_cycles = wall_clock_lo() - t0;
        }
    } else if (cmd.op == TT_DEC_OP_GDN_TEST) {
        if (cmd.flags & TT_DEC_FLAG_RESET_STATE) {
            gdn_reset_l1_state();
        }
        ++g_round;
        if (g_cfg.core_idx == 0u) {
            mcast_all_src_dst(TT_DEC_L1_X_ACT_ADDR, TT_DEC_L1_X_ACT_ADDR, TT_Q38_DIM * 2u);
            round_release(g_round);
        } else {
            wait_round(g_round);
        }
        const DecLayerDesc &ld = ((const DecLayerDesc *)TT_DEC_L1_LAYERS_ADDR)[cmd.layer_start];
        const uint32_t t0 = wall_clock_lo();
        run_gdn_step(ld, false);
        if (g_cfg.core_idx == 0u) {
            st.total_cycles = wall_clock_lo() - t0;
        }
    } else if (cmd.op == TT_DEC_OP_QSA_TEST) {
        ++g_round;
        if (g_cfg.core_idx == 0u) {
            mcast_all_src_dst(TT_DEC_L1_X_ACT_ADDR, TT_DEC_L1_X_ACT_ADDR, TT_Q38_DIM * 2u);
            round_release(g_round);
        } else {
            wait_round(g_round);
        }
        const DecLayerDesc &ld = ((const DecLayerDesc *)TT_DEC_L1_LAYERS_ADDR)[cmd.layer_start];
        const DecGlobalDesc &gd = *(const DecGlobalDesc *)(TT_DEC_L1_LAYERS_ADDR + kGlobalOff);
        const uint32_t t0 = wall_clock_lo();
        const uint32_t sel =
            run_qsa_step(ld, gd, cmd.pos, (cmd.flags & TT_DEC_FLAG_KV_BFP4) != 0u, false, cmd.arg0 != 0u);
        if (g_cfg.core_idx == 0u) {
            st.total_cycles = wall_clock_lo() - t0;
            st.qsa_selected_blocks = sel;
        }
    } else if (cmd.op == TT_DEC_OP_MOE_TEST) {
        ++g_round;
        if (g_cfg.core_idx == 0u) {
            mcast_all_src_dst(TT_DEC_L1_X_ACT_ADDR, TT_DEC_L1_X_ACT_ADDR, TT_Q38_DIM * 2u);
            round_release(g_round);
        } else {
            wait_round(g_round);
        }
        const DecLayerDesc &ld = ((const DecLayerDesc *)TT_DEC_L1_LAYERS_ADDR)[cmd.layer_start];
        uint32_t top_e[TT_Q38_TOP_K]{};
        const uint32_t t0 = wall_clock_lo();
        run_moe_step(ld, false, top_e);
        if (g_cfg.core_idx == 0u) {
            st.total_cycles = wall_clock_lo() - t0;
            for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                st.moe_top_experts[k] = top_e[k];
            }
        }
    } else if (cmd.op == TT_DEC_OP_PLE_TEST) {
        if (cmd.flags & TT_DEC_FLAG_RESET_STATE) {
            ple_reset_l1_hist();
        }
        ++g_round;
        if (g_cfg.core_idx == 0u) {
            mcast_all_src_dst(TT_DEC_L1_X_ACT_ADDR, TT_DEC_L1_X_ACT_ADDR, TT_Q38_DIM * 2u);
            round_release(g_round);
        } else {
            wait_round(g_round);
        }
        gr_init_hres_from_bf16(TT_DEC_L1_X_ACT_ADDR);
        const DecPleDesc &ple = *(const DecPleDesc *)(TT_DEC_L1_LAYERS_ADDR + kPleOff);
        const float zero_inj[4] = {};
        const uint32_t t0 = wall_clock_lo();
        run_ple_step(ple, cmd.pos, false, zero_inj);
        if (g_cfg.core_idx == 0u) {
            st.total_cycles = wall_clock_lo() - t0;
        }
    } else if (cmd.op == TT_DEC_OP_HEAD_TEST) {
        ++g_round;
        if (g_cfg.core_idx == 0u) {
            mcast_all_src_dst(TT_DEC_L1_X_ACT_ADDR, TT_DEC_L1_X_ACT_ADDR, TT_Q38_DIM * 2u);
            round_release(g_round);
        } else {
            wait_round(g_round);
        }
        gr_init_hres_from_bf16(TT_DEC_L1_X_ACT_ADDR);
        const DecGlobalDesc &gd = *(const DecGlobalDesc *)(TT_DEC_L1_LAYERS_ADDR + kGlobalOff);
        const float zero_inj[4] = {};
        const uint32_t t0 = wall_clock_lo();
        run_gr_step(gd.term_gr, false, zero_inj, [&]() { lm_head_prefetch_first(gd); });
        run_lm_head_step(gd, cmd, true, (cmd.flags & TT_DEC_FLAG_DUMP_LOGITS) != 0u, st);
        if (g_cfg.core_idx == 0u) {
            st.total_cycles = wall_clock_lo() - t0;
        }
    } else if (cmd.op == TT_DEC_OP_CACHE_COPY) {
        const DecPleDesc &ple = *(const DecPleDesc *)(TT_DEC_L1_LAYERS_ADDR + kPleOff);
        const auto *all_layers = (const DecLayerDesc *)TT_DEC_L1_LAYERS_ADDR;
        const uint32_t t0 = wall_clock_lo();
        run_dec_cache_copy(all_layers, ple, cmd);
        if (g_cfg.core_idx == 0u) {
            st.total_cycles = wall_clock_lo() - t0;
        }
    } else if (cmd.op == TT_DEC_OP_FORWARD_FULL) {
        const DecGlobalDesc &gd = *(const DecGlobalDesc *)(TT_DEC_L1_LAYERS_ADDR + kGlobalOff);
        const DecPleDesc &ple = *(const DecPleDesc *)(TT_DEC_L1_LAYERS_ADDR + kPleOff);
        const auto *all_layers = (const DecLayerDesc *)TT_DEC_L1_LAYERS_ADDR;
        if (cmd.flags & TT_DEC_FLAG_RESET_STATE) {
            gdn_reset_l1_state();
            ple_reset_l1_hist();
            qsa_reset_l1_tails();
        } else if (cmd.flags & TT_DEC_FLAG_LOAD_STATE) {
            dec_load_state_from_dram(all_layers, ple, cmd.layer_end);
        }
        const bool use_bfp4_kv = (cmd.flags & TT_DEC_FLAG_KV_BFP4) != 0u;
        const bool dump_logits = (cmd.flags & TT_DEC_FLAG_DUMP_LOGITS) != 0u;
        const uint32_t t_all0 = wall_clock_lo();
        dec_trace(1u, 0xFFFFu);
        dec_load_embed_to_hres(gd, cmd.token_id, (cmd.flags & TT_DEC_FLAG_HOST_EMBED) != 0u);

        bool has_pending_write = false;
        bool attn_gr_prefetched = false;
        float prev_inj[4] = {};
        for (uint32_t l = cmd.layer_start; l < cmd.layer_end; ++l) {
            dec_trace(1u, l);
            if (l == TT_Q38_PLE_LAYER && ple.enabled && (cmd.flags & TT_DEC_FLAG_RUN_PLE)) {
                const uint32_t tp = wall_clock_lo();
                run_ple_step(ple, cmd.pos, has_pending_write, prev_inj,
                             (cmd.flags & TT_DEC_FLAG_PLE_ASYNC) ? cmd.seq : 0u);
                has_pending_write = false;
                attn_gr_prefetched = false;
                if (g_cfg.core_idx == 0u) {
                    st.stage_cycles[4] += wall_clock_lo() - tp;
                }
            }
            const DecLayerDesc &ld = all_layers[l];
            // 1. Attn GR (fuses previous MoE GR Write!) + async prefetch of GDN/QSA proj!
            const uint32_t tg0 = wall_clock_lo();
            run_gr_step(
                ld.attn_gr, has_pending_write, prev_inj,
                [&]() {
                    if (ld.is_qsa) {
                        qsa_prefetch_first(ld);
                    } else {
                        gdn_prefetch_first(ld);
                    }
                },
                l * 2u, attn_gr_prefetched);
            attn_gr_prefetched = false;
            const auto *ip0 = (const float *)(TT_DEC_L1_GR_CTRL_ADDR + 20u * 32u);
            for (uint32_t s = 0u; s < 4u; ++s) {
                prev_inj[s] = ip0[s];
            }
            const uint32_t tg1 = wall_clock_lo();
            if (g_cfg.core_idx == 0u) {
                st.stage_cycles[0] += tg1 - tg0;
            }
            // 2. GDN or QSA core (overlaps next mlp_gr down_proj prefetch with final r_out PCIe round)!
            if (ld.is_qsa) {
                const uint32_t sel = run_qsa_step(ld, gd, cmd.pos, use_bfp4_kv, true, true, &ld.mlp_gr);
                if (g_cfg.core_idx == 0u) {
                    st.stage_cycles[2] += wall_clock_lo() - tg1;
                    st.qsa_selected_blocks = sel;
                }
            } else {
                run_gdn_step(ld, true, true, &ld.mlp_gr);
                if (g_cfg.core_idx == 0u) {
                    st.stage_cycles[1] += wall_clock_lo() - tg1;
                }
            }
            // 3. MLP GR (fuses GDN/QSA GR Write!) + async prefetch of MoE router!
            const uint32_t tg2 = wall_clock_lo();
            run_gr_step(ld.mlp_gr, true, prev_inj, [&]() { moe_prefetch_first(ld); }, l * 2u + 1u, true);
            const auto *ip1 = (const float *)(TT_DEC_L1_GR_CTRL_ADDR + 20u * 32u);
            for (uint32_t s = 0u; s < 4u; ++s) {
                prev_inj[s] = ip1[s];
            }
            const uint32_t tg3 = wall_clock_lo();
            if (g_cfg.core_idx == 0u) {
                st.stage_cycles[0] += tg3 - tg2;
            }
            // 4. MoE core (overlaps next attn_gr/term_gr down_proj prefetch with r_dn PCIe round, except before PLE)!
            const DecGrDesc *next_gr = nullptr;
            if (l + 1u < cmd.layer_end) {
                const bool next_is_ple =
                    (l + 1u == TT_Q38_PLE_LAYER && ple.enabled && (cmd.flags & TT_DEC_FLAG_RUN_PLE));
                if (!next_is_ple) {
                    next_gr = &all_layers[l + 1u].attn_gr;
                    attn_gr_prefetched = true;
                }
            } else if (cmd.flags & TT_DEC_FLAG_COMPUTE_HEAD) {
                next_gr = &gd.term_gr;
                attn_gr_prefetched = true;
            }
            uint32_t top_e[TT_Q38_TOP_K]{};
            run_moe_step(ld, true, top_e, next_gr);
            has_pending_write = true;
            if (g_cfg.core_idx == 0u) {
                st.stage_cycles[3] += wall_clock_lo() - tg3;
                for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                    st.moe_top_experts[k] = top_e[k];
                }
            }
        }
        if (cmd.flags & TT_DEC_FLAG_COMPUTE_HEAD) {
            const uint32_t th0 = wall_clock_lo();
            dec_trace(2u, 11u);
            run_gr_step(
                gd.term_gr, has_pending_write, prev_inj, [&]() { lm_head_prefetch_first(gd); }, 96u,
                attn_gr_prefetched);
            run_lm_head_step(gd, cmd, true, dump_logits, st);
            if (g_cfg.core_idx == 0u) {
                st.stage_cycles[6] += wall_clock_lo() - th0;
            }
        }
        if (g_cfg.core_idx == 0u) {
            st.total_cycles = wall_clock_lo() - t_all0;
        }
    }
    if (g_trace_on) {
        dec_trace_flush();
    }
}

} // namespace q38dec

extern "C" void brisc_main() {
    using namespace q38dec;
    const auto *src = (const volatile uint32_t *)TT_DEC_L1_CONFIG_ADDR;
    auto *dst = (uint32_t *)&g_cfg;
    for (uint32_t i = 0u; i < sizeof(DecConfig) / 4u; ++i) {
        dst[i] = src[i];
    }
    g_round = 0u;
    g_pcie_round = 0u;
    g_trace_on = false;
    g_trace_idx = 0u;

    dec_hw_init();

    // Boot barrier via round 1 across all chips & helpers!
    ++g_round;
    if (!g_cfg.is_lead) {
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
        wait_round(g_round);
    } else if (g_cfg.core_idx == 0u) {
        round_gather_equal(g_cfg.num_helpers, TT_DEC_L1_SUB_BUF_ADDR, 0u, g_round);
    } else {
        wait_round(g_round);
    }

    volatile DecCmd &cmd_l1 = *(volatile DecCmd *)TT_DEC_L1_CMD_ADDR;
    volatile DecStatus &st_l1 = *(volatile DecStatus *)TT_DEC_L1_STATUS_ADDR;
    if (g_cfg.core_idx == 0u) {
        FENCE();
        st_l1.done_seq = 0xB007DEC1u;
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
            mcast_all_src_dst(TT_DEC_L1_CMD_ADDR, TT_DEC_L1_CMD_ADDR, sizeof(DecCmd));
            round_release(g_round);
        } else {
            wait_round(g_round);
        }

        DecCmd cmd{};
        const auto *cs = (const volatile uint32_t *)TT_DEC_L1_CMD_ADDR;
        auto *cd = (uint32_t *)&cmd;
        for (uint32_t i = 0u; i < sizeof(DecCmd) / 4u; ++i) {
            cd[i] = cs[i];
        }
        seen_seq = cmd.seq;
        g_expert_gen = cmd.expert_gen;

        if (cmd.op == TT_DEC_OP_STOP) {
            if (g_cfg.core_idx == 0u) {
                FENCE();
                st_l1.done_seq = TT_DEC_OP_STOP;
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

        dispatch_cmd(cmd, st_l1);
        if (g_cfg.core_idx == 0u) {
            FENCE();
            st_l1.done_seq = seen_seq;
            FENCE();
        }
    }
}
