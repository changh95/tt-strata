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
