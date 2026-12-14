// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dedicated Track 2 Multi-Row `batch_mtp` Firmware (`_out/brisc_qwen38_batch_mtp.inc`):
// 8 leads + 112 helpers/chip, ERISC1 2-VC ring collectives, nearest-endpoint DRAM,
// single-weight-read R=1..32 multi-row MVMUL, zero-transpose SFPU GR, union-expert MoE,
// batched GDN/QSA, autonomous on-device MTP-3/4, and per-core TT_LAB_TRACE=1.
#include "qwen38_bm_cache.h"
#include "qwen38_switch_fw.h"
#if defined(TT_BM_WITH_IQDEC_TEST) && defined(TT_BM_WITH_TEST_OPS)
#define DS41_IQDEC_OP 1     // tt-strata Q-D D2-a: the IQ decode bench, in the test image of a TT_BM_IQDEC=1 build only
#include "ds41_iqdec.h"     // global: run_iqdec_test below uses it inside the namespace
#endif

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

namespace q38bm {

static constexpr uint32_t kLayersBytes = kBmLayersBytes;
static constexpr uint32_t kGlobalOff = kBmGlobalOff;
static constexpr uint32_t kPleOff = kBmPleOff;
static_assert(kPleOff + sizeof(BmPleDesc) <= 0x6000u);

[[gnu::noinline, gnu::optimize("Os")]] static void preload_gr_hc_norms() {
    if (!g_cfg.is_lead || g_cfg.num_leads < 8u)
        return;
    const uint32_t s = g_cfg.core_idx & 3u, half = g_cfg.core_idx >> 2;
    const auto *layers = (const BmLayerDesc *)TT_BM_L1_LAYERS_ADDR;
    const auto &gd = *(const BmGlobalDesc *)(TT_BM_L1_LAYERS_ADDR + kGlobalOff);
    // On gr64 silicon, each Lead only owns 10 strips (320 B + 64 B zero-pad = 384 B/GR), freeing 207 KB for P2P RX!
    const bool use64 = gr32_enabled();
    const uint32_t rlen = use64 ? 320u : 2560u;
    const uint32_t stride = use64 ? 384u : 2560u;
    uint32_t infl = 0u;
    auto load_one = [&](uint32_t addr, uint32_t idx) {
        if (addr == 0u)
            return;
        const uint32_t dst = TT_BM_L1_LEAD_HCNW_ADDR + idx * stride;
        noc_read_async(g_cfg.dram_coord[s], addr + half * 2560u, dst, rlen, ID_SYNC);
        if (use64) {
            auto *zp = (uint32_t *)(dst + 320u);
            for (uint32_t w = 0u; w < 16u; ++w)
                zp[w] = 0u;
        }
        if (++infl == 8u) {
            noc_wait_id(NOC0_BASE, ID_SYNC);
            infl = 0u;
        }
    };
    for (uint32_t l = 0u; l < TT_Q38_LAYERS; ++l) {
        load_one(layers[l].attn_gr.hc_norm_addr, l * 2u);
        load_one(layers[l].mlp_gr.hc_norm_addr, l * 2u + 1u);
    }
    load_one(gd.term_gr.hc_norm_addr, 96u);
    if (use64) {
        load_one(layers[TT_Q38_LAYERS].attn_gr.hc_norm_addr, 97u);
        load_one(layers[TT_Q38_LAYERS].mlp_gr.hc_norm_addr, 98u);
        load_one(gd.mtp_term_gr.hc_norm_addr, 99u);
    }
    noc_wait_id(NOC0_BASE, ID_SYNC);
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void preload_gdn_conv_w() {
    if (g_cfg.is_lead || g_cfg.num_helpers < 112u)
        return;
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t conv_cnt = (h < 160u) ? ((159u - h) / nh + 1u) : 0u;
    if (conv_cnt == 0u)
        return;
    const auto *layers = (const BmLayerDesc *)TT_BM_L1_LAYERS_ADDR;
    uint32_t infl = 0u;
    for (uint32_t l = 0u; l < TT_Q38_LAYERS; ++l) {
        if (!layers[l].is_qsa && layers[l].gdn_conv_w_addr != 0u && layers[l].sub_idx < 36u) {
            for (uint32_t i = 0u; i < conv_cnt; ++i) {
                const uint32_t s = h + i * nh;
                noc_read_async(g_cfg.dram_coord[s & 7u], layers[l].gdn_conv_w_addr + (s >> 3) * 128u,
                               TT_BM_L1_GDN_CW_ADDR + (layers[l].sub_idx * 2u + i) * 128u, 128u, ID_SYNC);
                if (++infl == 8u) {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    infl = 0u;
                }
            }
        }
    }
    noc_wait_id(NOC0_BASE, ID_SYNC);
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void load_descriptors_from_dram() {
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        if (g_cfg.layers_dram_addr != 0u) {
            noc_read_sync(g_cfg.dram_coord[0], g_cfg.layers_dram_addr, TT_BM_L1_LAYERS_ADDR,
                          (kLayersBytes + 63u) & ~63u);
        }
        if (g_cfg.global_dram_addr != 0u) {
            noc_read_sync(g_cfg.dram_coord[0], g_cfg.global_dram_addr, TT_BM_L1_LAYERS_ADDR + kGlobalOff,
                          (sizeof(BmGlobalDesc) + 63u) & ~63u);
        }
        if (g_cfg.ple_dram_addr != 0u) {
            noc_read_sync(g_cfg.dram_coord[0], g_cfg.ple_dram_addr, TT_BM_L1_LAYERS_ADDR + kPleOff,
                          (sizeof(BmPleDesc) + 63u) & ~63u);
        }
        mcast_all_src_dst(TT_BM_L1_LAYERS_ADDR, TT_BM_L1_LAYERS_ADDR, (kPleOff + sizeof(BmPleDesc) + 63u) & ~63u);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    preload_gr_hc_norms();
    preload_gdn_conv_w();
}

// Step 1 Micro-Gate A: ERISC1 2-VC ring L1 All-Gather latency + bit-exact payload verifier.
// arg0 = per-chip slice bytes (multiple of 256 B, <= 114688 B), arg1 = repeats, arg2 = verify (0/1), arg3 = full_round
// (0=ERISC1 only, 1=collect+ERISC1+mcast).
[[gnu::noinline, gnu::optimize("Os")]] static void run_bench_eth(const BmCmd &cmd, volatile BmStatus &st) {
    const uint32_t slice = cmd.arg0;
    const uint32_t repeats = cmd.arg1 ? cmd.arg1 : 1u;
    const uint32_t verify = cmd.arg2;
    const uint32_t full_round = cmd.arg3;
    uint32_t errors = 0u;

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
    for (uint32_t r = 0u; r < repeats; ++r) {
        ++g_round;
        const uint32_t seq = g_round;
        if (g_cfg.core_idx == 0u) {
            if (verify) {
                auto *p = (uint32_t *)(TT_BM_L1_SUB_BUF_ADDR + g_cfg.chip_idx * slice);
                const uint32_t base_v = (seq * 1315423911u) ^ (g_cfg.chip_idx << 20);
                for (uint32_t w = 0u; w < slice / 4u; ++w) {
                    p[w] = base_v + w;
                }
            }
            if (full_round) {
                round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, slice, seq);
            } else {
                bm_ring_ag_root(TT_BM_L1_SUB_BUF_ADDR, slice);
            }
            if (verify) {
                const auto *rx = (const uint32_t *)TT_BM_L1_SUB_BUF_ADDR;
                for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
                    const uint32_t base_v = (seq * 1315423911u) ^ (c << 20);
                    const uint32_t off = (c * slice) / 4u;
                    for (uint32_t w = 0u; w < slice / 4u; ++w) {
                        if (rx[off + w] != base_v + w) {
                            ++errors;
                        }
                    }
                }
            }
        } else if (full_round) {
            if (!g_cfg.is_lead) {
                round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
            }
            wait_round(seq);
        }
    }
    const uint32_t elapsed = wall_clock_lo() - t0;
    ++g_round;
    if (!g_cfg.is_lead) {
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
        wait_round(g_round);
    } else if (g_cfg.core_idx == 0u) {
        round_barrier_all(g_cfg.num_helpers, g_round);
        st.total_cycles = elapsed;
        st.bench_errors = errors;
    } else {
        wait_round(g_round);
    }
}

// Step 1 Micro-Gate B: Multi-row (R = 1..32, G = 1..4) nearest-endpoint BFP8-LoFi / BFP4 / BF16 MVMUL
// reading each weight strip ONCE across all G groups!
// arg0 = dram_addr, arg1 = cols, arg2 = total_strips, arg3 = wfmt, arg4 = strip_bytes.
// Input tiled BF16 X is pre-loaded in Root's TT_BM_L1_X_ACT_ADDR; FP32 output gathered to Root's SUB_BUF!
[[gnu::noinline, gnu::optimize("Os")]] static void run_bench_mvmul(const BmCmd &cmd, volatile BmStatus &st) {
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
        const uint32_t stg_stride = (sb <= TT_BM_W_SLOT_STRIDE) ? TT_BM_W_SLOT_STRIDE : 0x18000u;
        if (count > 0u) {
            mvmul_setup(wfmt, k_tiles, TT_BM_L1_X_ACT_ADDR, true, row1);
            for (uint32_t i = 0u; i < 2u && i < count; ++i) {
                const uint32_t s = h + i * nh;
                noc_read_async(g_cfg.dram_coord[s & 7u], dram_base + (s >> 3) * sb,
                               TT_BM_L1_W_STAGE_ADDR + (i & 1u) * stg_stride, sb, i & 1u);
            }
            uint32_t wr_infl = 0u;
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t slot = i & 1u;
                noc_wait_id(NOC0_BASE, slot);
                const uint32_t stage = TT_BM_L1_W_STAGE_ADDR + slot * stg_stride;
                const uint32_t out_l1 = TT_BM_L1_SCRATCH_ADDR + (i & 7u) * (ng * out_gstride);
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

[[gnu::noinline, gnu::optimize("Os")]] static const BmGlobalDesc &bm_test_init_hres(const BmCmd &cmd) {
    g_gr32_use_low = false;
    const bool row1 = (cmd.rows == 1u);
    const uint32_t ng = row1 ? 1u : ((cmd.rows + 7u) >> 3);
    const uint32_t xb = row1 ? (TT_Q38_DIM * 2u) : (ng * TT_BM_X_GROUP_STRIDE);
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, xb);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    const auto &gd = *(const BmGlobalDesc *)(TT_BM_L1_LAYERS_ADDR + kGlobalOff);
    gr_init_hres_from_xact(cmd.rows, gd.ttsim_hres_addr);
    return gd;
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_op_gr_test(const BmCmd &cmd, volatile BmStatus &st) {
    const auto &gd = bm_test_init_hres(cmd);
    const auto &ld = ((const BmLayerDesc *)TT_BM_L1_LAYERS_ADDR)[cmd.layer_start];
    float zero_inj[TT_BM_MAX_ROWS * 4u]{};
    float inj1[TT_BM_MAX_ROWS * 4u]{};
    const uint32_t t0 = wall_clock_lo();
    run_gr_step(ld.attn_gr, cmd.rows, false, zero_inj, inj1, GR_PF_NONE, 0u, 0u, 0u, 0xFFFFFFFFu, false,
                gd.ttsim_hres_addr, gd.ttsim_norm_addr);
    if (cmd.arg0 != 0u) {
        run_gr_step(ld.mlp_gr, cmd.rows, true, inj1, nullptr, GR_PF_NONE, 0u, 0u, 0u, 0xFFFFFFFFu, false,
                    gd.ttsim_hres_addr, gd.ttsim_norm_addr);
    }
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = wall_clock_lo() - t0;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_op_ple_test(const BmCmd &cmd, volatile BmStatus &st) {
    const auto &gd = bm_test_init_hres(cmd);
    const auto &ple = *(const BmPleDesc *)(TT_BM_L1_LAYERS_ADDR + kPleOff);
    float z_inj[TT_BM_MAX_ROWS * 4u]{};
    const uint32_t t0 = wall_clock_lo();
    run_ple_step(ple, cmd, false, z_inj, 0u, gd.ttsim_hres_addr);
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = wall_clock_lo() - t0;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_op_head_test(const BmCmd &cmd, volatile BmStatus &st) {
    const auto &gd = bm_test_init_hres(cmd);
    float z_inj[TT_BM_MAX_ROWS * 4u]{};
    const uint32_t t0 = wall_clock_lo();
    run_gr_step(gd.term_gr, cmd.rows, false, z_inj, nullptr, GR_PF_LM_HEAD, gd.lm_head_addr, gd.lm_head_strips,
                TT_Q38_DIM * 17u, 0xFFFFFFFFu, false, gd.ttsim_hres_addr, gd.ttsim_norm_addr);
    run_lm_head_step(gd, cmd, cmd.rows, true, (cmd.flags & TT_BM_FLAG_NEED_TOP32) != 0u, st);
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = wall_clock_lo() - t0;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_load_state_from_dram(const BmLayerDesc *layers, uint32_t max_l,
                                                                           uint32_t handoff_hres_addr,
                                                                           uint32_t uslot = 0u, bool l1_gdn = true,
                                                                           bool b8_conv = false) {
    bm_sync_l1_slot(layers, max_l, uslot, false, l1_gdn, b8_conv);
    if (handoff_hres_addr != 0u) {
        if (gr32_enabled()) {
            if (gr32_is_owner()) {
                uint32_t s = 0u, q = 0u;
                gr32_my_sq(s, q);
                noc_read_sync(g_cfg.dram_coord[s], handoff_hres_addr + q * 640u, gr32_hres_addr(q), 640u);
            }
        } else if (g_cfg.is_lead && g_cfg.num_leads >= 8u && g_cfg.core_idx < 8u) {
            const uint32_t ls = g_cfg.core_idx & 3u, lh = g_cfg.core_idx >> 2;
            noc_read_sync(g_cfg.dram_coord[ls], handoff_hres_addr + lh * 5120u, TT_BM_L1_LEAD_HRES_ADDR, 5120u);
        } else if (g_cfg.is_lead && g_cfg.num_leads < 8u && g_cfg.core_idx == 0u) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                noc_read_sync(g_cfg.dram_coord[s], handoff_hres_addr, TT_BM_L1_LEAD_HRES_ADDR + s * 10240u, 10240u);
            }
        }
    }
    bm_cache_barrier();
}

#include "ds41_bm_iqdec.h" // tt-strata Q-D D2-a: TT_BM_OP_IQDEC_TEST (only with DS41_IQDEC_OP)

#if defined(TT_BM_WITH_TEST_OPS) && !defined(DS41_IQDEC_OP)
// tt-strata Q-L A3: bench/component-test ops are built into brisc_qwen38_batch_mtp_test.inc (used by qwen38-bm-check,
// qwen38-sample-check, qwen38-grammar-check) and dead-stripped from the serving image so it has room for HiFi2 and B1.
// TT_BM_OP_BENCH_MVMUL stays in both images because Unified Vision Tower (qwen38_unified_vis.h) uses it.
#define BM_TEST_OP(x) (x)
#else
// tt-strata Q-D D2-a: the IQ decode test image (DS41_IQDEC_OP) drops the component-test ops too, for code room.
#define BM_TEST_OP(x) (false && (x))
#endif

[[gnu::optimize("Os")]] static void dispatch_cmd(const BmCmd &cmd, volatile BmStatus &st) {
#ifndef TT_BM_WITH_TEST_OPS
    g_bm_hifi2 = (cmd.flags & TT_BM_FLAG_HIFI2) != 0u;
#endif
    g_trace_on = (cmd.flags & TT_BM_FLAG_TRACE) != 0u;
#if TT_BM_ENABLE_CPU_LANE
    g_bm_cpu_lane = (cmd.flags & TT_BM_FLAG_CPU_LANE) != 0u;
    g_bm_cmd_seq = cmd.seq;
#endif
#if TT_BM_ENABLE_PULL_STRESS
    g_p2p_pull_stress = ((cmd.flags & TT_BM_FLAG_P2P_PULL_STRESS) != 0u) && !g_trace_on && !g_cfg.is_lead &&
                        (g_cfg.helper_idx == 55u) &&
                        (cmd.op == TT_BM_OP_FORWARD_FULL || cmd.op == TT_BM_OP_MTP_DRAFT);
#endif
    if (g_trace_on) {
        bm_trace_reset();
    }
    if (cmd.flags & TT_BM_FLAG_RELOAD_DESC) {
        load_descriptors_from_dram();
    }
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = 0u;
        st.bench_errors = 0u;
        st.qsa_selected_blocks = 0u;
        st.moe_unique_experts = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            st.stage_cycles[i] = 0u;
        }
    }
#if defined(DS41_IQDEC_OP)
    if (cmd.op == TT_BM_OP_IQDEC_TEST) {
        run_iqdec_test(cmd, st);
    } else
#endif
    if (BM_TEST_OP(cmd.op == TT_BM_OP_PING)) {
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
    } else if (BM_TEST_OP(cmd.op == TT_BM_OP_BENCH_ETH)) {
        run_bench_eth(cmd, st);
    } else if (cmd.op == TT_BM_OP_BENCH_MVMUL) {
        run_bench_mvmul(cmd, st);
    } else if (BM_TEST_OP(cmd.op == TT_BM_OP_GR_TEST)) {
        run_op_gr_test(cmd, st);
    } else if (BM_TEST_OP(cmd.op == TT_BM_OP_GDN_TEST)) {
        if (cmd.flags & TT_BM_FLAG_RESET_STATE) {
            gdn_reset_l1_state();
        }
        const bool row1 = (cmd.rows == 1u);
        const uint32_t ng = row1 ? 1u : ((cmd.rows + 7u) >> 3);
        const uint32_t xb = row1 ? (TT_Q38_DIM * 2u) : (ng * TT_BM_X_GROUP_STRIDE);
        ++g_round;
        if (g_cfg.core_idx == 0u) {
            mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, xb);
            round_barrier_all(g_cfg.num_helpers, g_round);
        } else if (!g_cfg.is_lead) {
            round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
            wait_round(g_round);
        } else {
            wait_round(g_round);
        }
        const auto &ld = ((const BmLayerDesc *)TT_BM_L1_LAYERS_ADDR)[cmd.layer_start];
        const uint32_t t0 = wall_clock_lo();
        run_gdn_step(ld, cmd, false);
        if (g_cfg.core_idx == 0u) {
            st.total_cycles = wall_clock_lo() - t0;
        }
    } else if (BM_TEST_OP(cmd.op == TT_BM_OP_QSA_TEST)) {
        const bool row1 = (cmd.rows == 1u);
        const uint32_t ng = row1 ? 1u : ((cmd.rows + 7u) >> 3);
        const uint32_t xb = row1 ? (TT_Q38_DIM * 2u) : (ng * TT_BM_X_GROUP_STRIDE);
        ++g_round;
        if (g_cfg.core_idx == 0u) {
            mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, xb);
            round_release(g_round);
        } else {
            wait_round(g_round);
        }
        const auto &ld = ((const BmLayerDesc *)TT_BM_L1_LAYERS_ADDR)[cmd.layer_start];
        const auto &gd = *(const BmGlobalDesc *)(TT_BM_L1_LAYERS_ADDR + kGlobalOff);
        const uint32_t t0 = wall_clock_lo();
        const uint32_t sel = run_qsa_step(ld, gd, cmd, false);
        if (g_cfg.core_idx == 0u) {
            st.total_cycles = wall_clock_lo() - t0;
            st.qsa_selected_blocks = sel;
        }
    } else if (BM_TEST_OP(cmd.op == TT_BM_OP_MOE_TEST)) {
        const bool row1 = (cmd.rows == 1u);
        const uint32_t ng = row1 ? 1u : ((cmd.rows + 7u) >> 3);
        const uint32_t xb = row1 ? (TT_Q38_DIM * 2u) : (ng * TT_BM_X_GROUP_STRIDE);
        ++g_round;
        if (g_cfg.core_idx == 0u) {
            mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, xb);
            round_release(g_round);
        } else {
            wait_round(g_round);
        }
        const auto &ld = ((const BmLayerDesc *)TT_BM_L1_LAYERS_ADDR)[cmd.layer_start];
        const uint32_t t0 = wall_clock_lo();
        const uint32_t nu = run_moe_step(ld, cmd.rows, false);
        if (g_cfg.core_idx == 0u) {
            st.total_cycles = wall_clock_lo() - t0;
            st.moe_unique_experts = nu;
        }
    } else if (BM_TEST_OP(cmd.op == TT_BM_OP_PLE_TEST)) {
        run_op_ple_test(cmd, st);
    } else if (BM_TEST_OP(cmd.op == TT_BM_OP_HEAD_TEST)) {
        run_op_head_test(cmd, st);
    } else if (cmd.op == TT_BM_OP_MTP_PREFILL) {
        const auto *layers = (const BmLayerDesc *)TT_BM_L1_LAYERS_ADDR;
        const auto &gd = *(const BmGlobalDesc *)(TT_BM_L1_LAYERS_ADDR + kGlobalOff);
        const uint32_t t0 = wall_clock_lo();
        run_mtp_prefill(gd, layers[48], cmd);
        if (g_cfg.core_idx == 0u)
            st.total_cycles = wall_clock_lo() - t0;
    } else if (cmd.op == TT_BM_OP_MTP_DRAFT) {
        const auto *layers = (const BmLayerDesc *)TT_BM_L1_LAYERS_ADDR;
        const auto &gd = *(const BmGlobalDesc *)(TT_BM_L1_LAYERS_ADDR + kGlobalOff);
        if (cmd.flags & TT_BM_FLAG_LOAD_STATE) {
            const bool l1g = (cmd.batch_size == 1u) && ((cmd.flags & TT_BM_FLAG_L1_GDN) != 0u);
            g_gr32_use_low = l1g;
            bm_load_state_from_dram(layers, cmd.layer_end ? cmd.layer_end : 48u, cmd.arg2, cmd.user_slot[0], l1g, !l1g);
        }
        const uint32_t t0 = wall_clock_lo();
        run_mtp_draft(gd, layers[48], cmd, st);
        if (g_cfg.core_idx == 0u)
            st.total_cycles = wall_clock_lo() - t0;
    } else if (cmd.op == TT_BM_OP_ROLLBACK_CKPT) {
        const auto *layers = (const BmLayerDesc *)TT_BM_L1_LAYERS_ADDR;
        const auto &ple = *(const BmPleDesc *)(TT_BM_L1_LAYERS_ADDR + kPleOff);
        const uint32_t t0 = wall_clock_lo();
        run_rollback_ckpt(layers, ple, cmd);
        if (g_cfg.core_idx == 0u)
            st.total_cycles = wall_clock_lo() - t0;
    } else if (cmd.op == TT_BM_OP_CACHE_COPY) {
        const auto *layers = (const BmLayerDesc *)TT_BM_L1_LAYERS_ADDR;
        const auto &ple = *(const BmPleDesc *)(TT_BM_L1_LAYERS_ADDR + kPleOff);
        const uint32_t t0 = wall_clock_lo();
        run_bm_cache_copy(layers, ple, cmd);
        if (g_cfg.core_idx == 0u)
            st.total_cycles = wall_clock_lo() - t0;
    } else if (cmd.op == TT_BM_OP_FORWARD_FULL) {
        const bool l1g = (cmd.batch_size == 1u) && (cmd.rows <= 8u) && ((cmd.flags & TT_BM_FLAG_L1_GDN) != 0u);
        g_gr32_use_low = l1g;
        const auto *layers = (const BmLayerDesc *)TT_BM_L1_LAYERS_ADDR;
        const auto &gd = *(const BmGlobalDesc *)(TT_BM_L1_LAYERS_ADDR + kGlobalOff);
        const auto &ple = *(const BmPleDesc *)(TT_BM_L1_LAYERS_ADDR + kPleOff);
        if (cmd.flags & TT_BM_FLAG_LOAD_STATE) {
            bm_load_state_from_dram(layers, cmd.layer_end, cmd.arg2, cmd.user_slot[0], l1g, !l1g);
        }
        run_forward_full(layers, gd, ple, cmd, st);
    }
    if (g_trace_on) {
        bm_trace_flush();
    }
#if TT_BM_ENABLE_PULL_STRESS
    g_p2p_pull_stress = false;
#endif
}

} // namespace q38bm

extern "C" [[gnu::optimize("Os")]] void brisc_main() {
    using namespace q38bm;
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
    g_gr32_use_low = false;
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
        g_expert_gen = cmd.expert_gen;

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

        dispatch_cmd(cmd, st_l1);
        if (g_cfg.core_idx == 0u) {
            FENCE_L1();
            st_l1.done_seq = seen_seq;
            FENCE();
        }
    }
}
