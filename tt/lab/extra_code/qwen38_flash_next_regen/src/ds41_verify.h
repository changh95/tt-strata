// tt-strata Q-D Wave 2-1: multi-token verify window (T = 1 .. TT_DS41_MAX_VER = 6) + exact rollback + DSpark tap capture.
// Shared foundation for #2 (DSpark speculative verify) and #4 (D4b multi-user batching):
//   - All dense projections (wq_a+wkv, wq_b, ix_wq_b, wo_a, wo_b, router, shgu, shdn, lm_head) and mHC hc_fn run once across all T
//     rows via Blackhole Tensix FPU R <= 8 single-group matmuls (reading every weight strip from GDDR6 once).
//   - Resident MoE (M3 gu & M5 down) unions experts across all T rows in ascending expert-id order (bit-exact FP32 reduction).
//   - Batched CPU lane mailbox (hdr[0] = lane_tag | 0x80000000u) ships X_ACT (80 KB) + T picks straight into pinned host RAM;
//     host computes union missed experts with multi-token AVX-512 iq512x_rows(..., nt) in parallel with M3/M4/M5.
//   - Exact causal window attention uses ring_bak for any ring slot in [p0 - 127 .. p0 - 1] overwritten by verify tokens u > t.
//   - OP_ROLLBACK restores ring[keep..T-1] and ratio-2 state_dram from cmp_snap[keep-1] across all 40 layers in parallel (< 30 us).
// Included by brisc_ds41_bm.cpp inside namespace ds41bm after ds41_forward.h.
#pragma once

#include "ds41_desc.h"

static inline const Ds41VerifyDesc &ds41_vdesc() {
    return *(const Ds41VerifyDesc *)TT_DS41_L1_VER_VDESC_ADDR;
}

static inline const float *ds41_ver_rope(uint32_t t, uint32_t which) {
    return (const float *)(TT_DS41_L1_VER_ROPE_ADDR + t * 768u + which * 256u);
}

static inline bool ds41_ver_multi(const Ds41VerifyDesc &v) {
    return (v.ver_flags & TT_DS41_VER_MULTI) != 0u;
}

static inline uint32_t ds41_ver_pos(const Ds41VerifyDesc &v, uint32_t t) {
    return ds41_ver_multi(v) ? v.tok_pos[t] : (v.p0 + t);
}

static inline Ds41AttnDesc ds41_ver_attn_for(const Ds41AttnDesc &base, const Ds41GlobalDesc &g, const Ds41VerifyDesc &v, uint32_t t) {
    Ds41AttnDesc r = base;
    if (ds41_ver_multi(v)) {
        ds41_patch_slot_kv(r, g, v.tok_slot[t]);
    }
    return r;
}

// Multi-row (T <= 6, row1 = false) strip matmul across 112 helpers, double-buffered through both 160 KB staging slots.
// x layout: [k/16][8 rows][16 cols] BF16 (x1 used for s >= n0).
// Output:
//   - dram_out:    DRAM ch 0, token-major [T][n_strips][16] F32 at out_base + t * (n_strips * 64) + s * 64
//   - token_major: root L1,   token-major [T][n_strips][16] F32 at out_base + t * (n_strips * 64) + s * 64
//   - strip-major: root L1,   strip-major [n_strips][T][16] F32 at out_base + s * (T * 64)
static void ds41_ver_mv_helpers(uint32_t dram, uint32_t k, uint32_t n_strips, uint32_t wfmt, uint32_t sb, uint32_t x0, uint32_t x1,
                                uint32_t n0, uint32_t out_base, uint32_t T, bool token_major, bool dram_out) {
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t count = (n_strips > h) ? ((n_strips - 1u - h) / nh + 1u) : 0u;
    if (count == 0u) {
        return;
    }
    const uint32_t k_tiles = k / 16u;
    const uint32_t x_gstride = k_tiles * 256u;
    uint32_t x_cur = (h < n0) ? x0 : x1;
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
    mvmul_setup(wfmt, k_tiles, x_cur, true, false);
    for (uint32_t i = 0u; i < 2u && i < count; ++i) {
        const uint32_t s = h + i * nh;
        noc_read_async(g_cfg.dram_coord[s & 7u], dram + (s >> 3) * sb, TT_DS41_L1_W_STAGE_ADDR + (i & 1u) * TT_DS41_W_SLOT_STRIDE,
                       sb, i & 1u);
    }
    const uint32_t dst_coord = dram_out ? g_cfg.dram_coord[0] : g_cfg.root_noc0;
    uint32_t wr_infl = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t s = h + i * nh;
        const uint32_t slot = i & 1u;
        const uint32_t xs = (s < n0) ? x0 : x1;
        if (xs != x_cur) {
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(wfmt, k_tiles, xs, true, false);
            x_cur = xs;
        }
        noc_wait_id(NOC0_BASE, slot);
        const uint32_t stage = TT_DS41_L1_W_STAGE_ADDR + slot * TT_DS41_W_SLOT_STRIDE;
        const uint32_t out_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + (i & 7u) * 512u;
        if (wr_infl == 8u) {
            noc_wait_id(NOC0_BASE, ID_SYNC);
            wr_infl = 0u;
        }
        uint32_t nc = 0u, na = 0u, nb = 0u;
        if (i + 2u < count) {
            const uint32_t ns = h + (i + 2u) * nh;
            nc = g_cfg.dram_coord[ns & 7u];
            na = dram + (ns >> 3) * sb;
            nb = sb;
        }
        if (wfmt == TT_Q38_WFMT_BFP4) {
            mvmul_strip_groups<false>(stage, x_cur, x_gstride, out_l1, 512u, k_tiles, wfmt, T, nc, na, nb, slot);
        } else {
            mvmul_strip_groups<true>(stage, x_cur, x_gstride, out_l1, 512u, k_tiles, wfmt, T, nc, na, nb, slot);
        }
        if (token_major || dram_out) {
            for (uint32_t t = 0u; t < T; ++t) {
                noc_write_async(dst_coord, out_base + t * (n_strips * 64u) + s * 64u, out_l1 + t * 64u, 64u, ID_SYNC);
            }
        } else {
            noc_write_async(dst_coord, out_base + s * (T * 64u), out_l1, T * 64u, ID_SYNC);
        }
        ++wr_infl;
    }
    noc_wait_id(NOC0_BASE, ID_SYNC);
}

// Multi-row (T <= 6) strip-segment matvec (strip-major output: [total_strips][T][16] F32 at root `out`).
static void ds41_ver_mv_segs(const Ds41MvSeg *seg, uint32_t n_seg, uint32_t out, uint32_t T) {
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    uint32_t total = 0u;
    for (uint32_t g = 0u; g < n_seg; ++g) {
        total += seg[g].n;
    }
    uint32_t wr_infl = 0u, i = 0u;
    uint32_t cur_fmt = 0xFFFFFFFFu, cur_x = 0xFFFFFFFFu, cur_k = 0u;
    for (uint32_t j = h; j < total; j += nh, ++i) {
        uint32_t g = 0u, s = j;
        while (s >= seg[g].n) {
            s -= seg[g].n;
            ++g;
        }
        const Ds41MvSeg &sg = seg[g];
        const uint32_t k_tiles = sg.k / 16u;
        if (sg.wfmt != cur_fmt || sg.x != cur_x || sg.k != cur_k) {
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(sg.wfmt, k_tiles, sg.x, true, false);
            cur_fmt = sg.wfmt;
            cur_x = sg.x;
            cur_k = sg.k;
        }
        noc_read_async(g_cfg.dram_coord[s & 7u], sg.dram + (s >> 3) * sg.sb, TT_DS41_L1_W_STAGE_ADDR, sg.sb, 0u);
        noc_wait_id(NOC0_BASE, 0u);
        const uint32_t out_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + (i & 7u) * 512u;
        if (wr_infl == 8u) {
            noc_wait_id(NOC0_BASE, ID_SYNC);
            wr_infl = 0u;
        }
        if (sg.wfmt == TT_Q38_WFMT_BFP4) {
            mvmul_strip_groups<false>(TT_DS41_L1_W_STAGE_ADDR, sg.x, k_tiles * 256u, out_l1, 512u, k_tiles, sg.wfmt, T);
        } else {
            mvmul_strip_groups<true>(TT_DS41_L1_W_STAGE_ADDR, sg.x, k_tiles * 256u, out_l1, 512u, k_tiles, sg.wfmt, T);
        }
        noc_write_async(g_cfg.root_noc0, out + (sg.base + s) * (T * 64u), out_l1, T * 64u, ID_SYNC);
        ++wr_infl;
    }
    noc_wait_id(NOC0_BASE, ID_SYNC);
}

// Multi-row mHC pre (T <= 6): 1 single hc_fn FPU pass (rows = T) -> T parallel Sinkhorn helpers (h = 0..T-1) -> X_ACT (80 KB).
[[gnu::noinline]] static void ds41_ver_mhc_pre(uint32_t T, uint32_t iters, uint32_t mhc_dram, float eps, float hc_eps) {
    const bool owner = ds41_mhc_is_owner();
    const bool helper = !g_cfg.is_lead;
    const uint32_t o = g_cfg.helper_idx;
    ++g_round;
    const uint32_t seq1 = g_round;
    if (owner) {
        constexpr uint32_t kK = TT_DS41_HC * TT_DS41_MHC_DIMS;            // 256
        constexpr uint32_t kKT = kK / 16u;                                // 16
        constexpr uint32_t kHx = TT_DS41_L1_GEN_SCRATCH_ADDR + 0x1000u;   // 4 KB: [16 kt][8][16] BF16
        const float *h_all = (const float *)TT_DS41_L1_VER_H_ADDR;
        const float *pre_all = (const float *)TT_DS41_L1_VER_PRE_ADDR;
        float *x_all = (float *)TT_DS41_L1_VER_X_ADDR;
        float *part_all = (float *)TT_DS41_L1_VER_PART_ADDR;
        uint16_t *hx = (uint16_t *)kHx;
        for (uint32_t i = 0u; i < kKT * 8u * 8u; ++i) {
            ((uint32_t *)hx)[i] = 0u;
        }
        for (uint32_t t = 0u; t < T; ++t) {
            const float *ht = h_all + t * kK;
            ds41_mhc_owner_ss_x(ht, pre_all + t * TT_DS41_HC, part_all + t * 32u, x_all + t * TT_DS41_MHC_DIMS);
            for (uint32_t kt = 0u; kt < kKT; ++kt) {
                uint16_t *dst = hx + (kt * 8u + t) * 16u;
                for (uint32_t d = 0u; d < 16u; ++d) {
                    dst[d] = q38_f32_to_bf16(ht[kt * 16u + d]);
                }
            }
        }
        FENCE_L1();
        noc_wait_id(NOC0_BASE, ID_PREFETCH);
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
        mvmul_setup(TT_Q38_WFMT_BF16, kKT, kHx, true, false);
        mvmul_strip_groups<true>(TT_DS41_L1_MHC_FN_ADDR, kHx, kKT * 256u, TT_DS41_L1_GEN_SCRATCH_ADDR, 512u, kKT,
                                 TT_Q38_WFMT_BF16, T);
        mvmul_strip_groups<true>(TT_DS41_L1_MHC_FN_ADDR + 8192u, kHx, kKT * 256u, TT_DS41_L1_GEN_SCRATCH_ADDR + 512u, 512u, kKT,
                                 TT_Q38_WFMT_BF16, T);
        const float *mv0 = (const float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
        const float *mv1 = (const float *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 512u);
        for (uint32_t t = 0u; t < T; ++t) {
            float *pt = part_all + t * 32u;
            for (uint32_t i = 0u; i < 16u; ++i) {
                pt[1u + i] = mv0[t * 16u + i];
            }
            for (uint32_t i = 0u; i < TT_DS41_HC_MIX - 16u; ++i) {
                pt[17u + i] = mv1[t * 16u + i];
            }
        }
        FENCE_L1();
        for (uint32_t t = 0u; t < T; ++t) {
            noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + t * (TT_DS41_MHC_OWNERS * 128u) + o * 128u,
                            TT_DS41_L1_VER_PART_ADDR + t * 128u, 128u, ID_SYNC);
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        round_contribute(0u, 0u, 0u, o, seq1);
        wait_round(seq1);
    } else if (g_cfg.core_idx == 0u) {
        round_collect(TT_DS41_MHC_OWNERS, seq1);
        round_release(seq1);
    } else {
        wait_round(seq1);
    }
    // Parallel Sinkhorn across T helpers (h = 0 .. T-1) instead of sequential T x Sinkhorn on Root!
    ++g_round;
    const uint32_t seq1b = g_round;
    if (helper && o < T) {
        noc_read_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + o * (TT_DS41_MHC_OWNERS * 128u), TT_DS41_L1_W_STAGE_ADDR,
                       TT_DS41_MHC_OWNERS * 128u, ID_SYNC);
        noc_read_async(g_cfg.dram_coord[0], mhc_dram, TT_DS41_L1_W_STAGE_ADDR + 0x4000u, 128u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        const float *misc = (const float *)(TT_DS41_L1_W_STAGE_ADDR + 0x4000u);
        auto &out_p = *(Ds41MhcParams *)(TT_DS41_L1_W_STAGE_ADDR + 0x4100u);
        ds41_mhc_root((const float *)TT_DS41_L1_W_STAGE_ADDR, TT_DS41_MHC_OWNERS, misc + TT_DS41_HC_MIX, misc, eps, hc_eps, iters,
                      out_p);
        FENCE_L1();
        round_contribute(TT_DS41_L1_W_STAGE_ADDR + 0x4100u, TT_DS41_L1_VER_MHC_PSRC_ADDR + o * 128u, 128u, o, seq1b);
        wait_round(seq1b);
    } else if (g_cfg.core_idx == 0u) {
        round_collect(T, seq1b);
        mcast_all_src_dst(TT_DS41_L1_VER_MHC_PSRC_ADDR, TT_DS41_L1_VER_MHC_PARAMS_ADDR, T * 128u);
        round_release(seq1b);
    } else {
        wait_round(seq1b);
    }
    ++g_round;
    const uint32_t seq2 = g_round;
    if (owner) {
        const auto *ps = (const Ds41MhcParams *)TT_DS41_L1_VER_MHC_PARAMS_ADDR;
        const float *x_all = (const float *)TT_DS41_L1_VER_X_ADDR;
        const float *w = (const float *)TT_DS41_L1_MHC_W_ADDR;
        uint16_t *xn = (uint16_t *)TT_DS41_L1_VER_XN_ADDR;                // [4 kt][8][16] BF16 = 1,024 B
        for (uint32_t i = 0u; i < 256u; ++i) {
            ((uint32_t *)xn)[i] = 0u;
        }
        uint16_t row64[TT_DS41_MHC_DIMS];
        for (uint32_t t = 0u; t < T; ++t) {
            ds41_mhc_owner_norm(x_all + t * TT_DS41_MHC_DIMS, ps[t].r_x, w, row64);
            for (uint32_t k4 = 0u; k4 < 4u; ++k4) {
                uint16_t *dst = xn + (k4 * 8u + t) * 16u;
                for (uint32_t d = 0u; d < 16u; ++d) {
                    dst[d] = row64[k4 * 16u + d];
                }
            }
        }
        FENCE_L1();
        round_contribute(TT_DS41_L1_VER_XN_ADDR, TT_BM_L1_X_ACT_ADDR + o * 1024u, 1024u, o, seq2);
        wait_round(seq2);
    } else if (g_cfg.core_idx == 0u) {
        round_collect(TT_DS41_MHC_OWNERS, seq2);
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, (TT_DS41_DIM / 16u) * 256u);
        round_release(seq2);
    } else {
        wait_round(seq2);
    }
}

// Multi-row mHC post on owners: y_base holds [4 chips][T][1280] F32 in SUB_BUF.
static inline void ds41_ver_mhc_post_owner(uint32_t T, uint32_t y_base) {
    const uint32_t o = g_cfg.helper_idx;
    const uint32_t c_o = o / 20u, loc_o = (o % 20u) * TT_DS41_MHC_DIMS;
    const auto *ps = (const Ds41MhcParams *)TT_DS41_L1_VER_MHC_PARAMS_ADDR;
    float *h_all = (float *)TT_DS41_L1_VER_H_ADDR;
    float *pre_all = (float *)TT_DS41_L1_VER_PRE_ADDR;
    for (uint32_t t = 0u; t < T; ++t) {
        const float *yt = (const float *)(y_base + (c_o * T + t) * (TT_DS41_DIM_CHIP * 4u) + loc_o * 4u);
        ds41_mhc_owner_post(h_all + t * (TT_DS41_HC * TT_DS41_MHC_DIMS), yt, ps[t]);
        for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
            pre_all[t * TT_DS41_HC + j] = ps[t].pre[j];
        }
    }
}

// Capture DSpark taps: hc_mean(h) across the 4 streams entering target layer slot `tap_idx` (0..2 for layers 37..39) -> tap_dram.
static void ds41_ver_capture_tap(const Ds41VerifyDesc &v, uint32_t tap_idx) {
    const bool owner = ds41_mhc_is_owner();
    const uint32_t o = g_cfg.helper_idx;
    ++g_round;
    const uint32_t seq = g_round;
    if (owner) {
        const float *h_all = (const float *)TT_DS41_L1_VER_H_ADDR;
        float *buf = (float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
        for (uint32_t t = 0u; t < v.T; ++t) {
            const float *ht = h_all + t * (TT_DS41_HC * TT_DS41_MHC_DIMS);
            for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
                buf[t * TT_DS41_MHC_DIMS + d] =
                    0.25f * (ht[d] + ht[TT_DS41_MHC_DIMS + d] + ht[2u * TT_DS41_MHC_DIMS + d] + ht[3u * TT_DS41_MHC_DIMS + d]);
            }
        }
        FENCE_L1();
        for (uint32_t t = 0u; t < v.T; ++t) {
            noc_write_async(g_cfg.dram_coord[0],
                            v.tap_dram + ((t * 3u + tap_idx) * TT_DS41_DIM + o * TT_DS41_MHC_DIMS) * 4u,
                            TT_DS41_L1_GEN_SCRATCH_ADDR + t * 256u, 256u, ID_SYNC);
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
}

// Multi-row Engram add (layers 1 & 14 only): reuses exact ds41_engram() per token (2/40 layers -> ~0.9 ms total for T = 6).
static void ds41_ver_engram(const Ds41TailDesc &ed, const Ds41VerifyDesc &v, uint32_t k_idx) {
    const bool owner = ds41_mhc_is_owner();
    for (uint32_t t = 0u; t < v.T; ++t) {
        if (owner) {
            const uint32_t *src = (const uint32_t *)(TT_DS41_L1_VER_H_ADDR + t * 1024u);
            uint32_t *dst = (uint32_t *)TT_DS41_L1_MHC_H_ADDR;
            for (uint32_t i = 0u; i < 256u; ++i) {
                dst[i] = src[i];
            }
        }
        ds41_root_load_mcast(v.engram_dram + (k_idx * v.T + t) * (TT_DS41_ENGRAM_IN * 2u), TT_BM_L1_X_ACT_ADDR, TT_DS41_ENGRAM_IN * 2u);
        ds41_engram(ed);
        if (owner) {
            const uint32_t *src = (const uint32_t *)TT_DS41_L1_MHC_H_ADDR;
            uint32_t *dst = (uint32_t *)(TT_DS41_L1_VER_H_ADDR + t * 1024u);
            for (uint32_t i = 0u; i < 256u; ++i) {
                dst[i] = src[i];
            }
        }
    }
}

// Multi-row attention sub-block (T = 1..6):
//   - Step 1 (wq_a+wkv+cmp+ixp), Step 3 (wq_b), Step 3b (ix_wq_b), Step 6 (wo_a), Step 7-8 (wo_b): 1 batched FPU pass (rows = T).
//   - Step 2 (ring + backup + compressor + cmp_snap + ix_wk): sequential t = 0..T-1 with 16-helper parallel ix_wk.
//   - Step 3b score/select + Step 4-5 FPU attention: per-token reusing exact ds41_attn_step3b_score_merge & ds41_attn_step4_5_core
//     with exact ring_bak resolution for overwritten sliding-window slots.
[[gnu::noinline]] static void ds41_ver_attn_layer(const Ds41AttnDesc &a, const Ds41VerifyDesc &v, uint32_t layer) {
    const bool helper = !g_cfg.is_lead;
    const bool root = g_cfg.core_idx == 0u;
    const uint32_t c = g_cfg.chip_idx, T = v.T;
    const float *misc = ds41_att_misc();
    const float eps = misc[TT_DS41_ATT_MISC_EPS];
    const bool compressed = (a.flags & TT_DS41_ATT_COMPRESSED) != 0u;
    const bool kv_src = (a.flags & TT_DS41_ATT_KV_SOURCE) != 0u;
    const bool ix_src = (a.flags & TT_DS41_ATT_INDEX_SOURCE) != 0u;
    const Ds41GlobalDesc &gd = ds41_gdesc();
    const bool multi = ds41_ver_multi(v);
    const bool do_bak = !multi && (v.ver_flags & TT_DS41_VER_BACKUP) != 0u;
    const uint32_t ring_bak_layer = v.ring_bak_dram + layer * (TT_DS41_MAX_VER * 1024u);
    const uint32_t cmp_snap_layer = v.cmp_snap_dram + layer * (TT_DS41_MAX_VER * TT_DS41_CMP_STATE_BYTES);

    // 1: wq_a (20) + wkv (8) [+ cmp (8/16)] [+ ixp (2 on chip 0)] -> strip-major [4 chips][kStep1][T][16] F32 in SUB_BUF
    constexpr uint32_t kWaQ = TT_DS41_Q_LORA_CHIP / 16u;               // 20
    constexpr uint32_t kWa = (TT_DS41_Q_LORA_CHIP + TT_DS41_KV_CHIP) / 16u;  // 28
    const uint32_t kStep1 = (kv_src || ix_src) ? 46u : kWa;
    const uint32_t kStep1Stride = kStep1 * T * 64u;
    ++g_round;
    uint32_t seq = g_round;
    if (helper) {
        Ds41MvSeg segs[3];
        uint32_t ns = 0u;
        segs[ns++] = {a.wa_dram, a.wa_sb, TT_Q38_WFMT_BFP8, TT_DS41_DIM, TT_BM_L1_X_ACT_ADDR, kWa, 0u};
        if (kv_src && a.cmp_n != 0u) {
            segs[ns++] = {a.cmp_dram, a.cmp_sb, TT_Q38_WFMT_BF16, TT_DS41_DIM, TT_BM_L1_X_ACT_ADDR, a.cmp_n, kWa};
        }
        if (ix_src && a.ixp_n != 0u) {
            segs[ns++] = {a.ixp_dram, a.ixp_sb, TT_Q38_WFMT_BF16, TT_DS41_DIM, TT_BM_L1_X_ACT_ADDR, a.ixp_n, 44u};
        }
        ds41_ver_mv_segs(segs, ns, TT_BM_L1_SUB_BUF_ADDR + c * kStep1Stride, T);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, kStep1Stride, seq);
    } else {
        wait_round(seq);
    }
    ds41_prof(DS41_PD_A1);

    // 2: T-parallel KV/ring/ring_bak + q_norm -> X_ACT (1 round for all 40 layers), then sequential compressor/ix_wk on kv_src only.
    constexpr uint32_t kKeyL1 = TT_DS41_L1_ROOT_VEC_ADDR + (2816u + TT_DS41_HEAD_DIM) * 4u;
    constexpr uint32_t kIxWSave = TT_DS41_L1_ROOT_VEC_ADDR + 14336u;   // root private: [6][32] F32 = 768 B (fits in 16 KB ROOT_VEC)
    ++g_round;
    seq = g_round;
    if (helper && g_cfg.helper_idx < 2u * T) {
        const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR;
        if (g_cfg.helper_idx < T) {
            const uint32_t t = g_cfg.helper_idx;
            const uint32_t pos_t = ds41_ver_pos(v, t), slot = pos_t % TT_DS41_WINDOW;
            const uint32_t ring_t = a.ring_dram + (multi ? v.tok_slot[t] * gd.slot_ring_stride : 0u);
            const float *cs_t = ds41_ver_rope(t, compressed ? 1u : 0u);
            if (!multi && (T > 1u || do_bak)) {
                noc_read_async(g_cfg.dram_coord[slot & 7u], ring_t + (slot >> 3) * 1024u, TT_DS41_L1_W_STAGE_ADDR + 0x2000u,
                               1024u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                noc_write_async(g_cfg.dram_coord[0], ring_bak_layer + t * 1024u, TT_DS41_L1_W_STAGE_ADDR + 0x2000u, 1024u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
            float *kv = (float *)TT_DS41_L1_W_STAGE_ADDR;
            for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                const float *g = ag + cc * kStep1 * T * 16u;
                for (uint32_t s = kWaQ; s < kWa; ++s) {
                    const float *sr = g + (s * T + t) * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        kv[cc * TT_DS41_KV_CHIP + (s - kWaQ) * 16u + l] = sr[l];
                    }
                }
            }
            const float rk = ds41_rms_scale(kv, TT_DS41_HEAD_DIM, 1.0f / float(TT_DS41_HEAD_DIM), eps);
            const float *wkn = misc + TT_DS41_ATT_MISC_KVN;
            for (uint32_t i = 0u; i < TT_DS41_HEAD_DIM; ++i) {
                kv[i] = kv[i] * rk * wkn[i];
            }
            ds41_rope_tail(kv, cs_t, false);
            uint16_t *kvb = (uint16_t *)(TT_DS41_L1_W_STAGE_ADDR + 0x1000u);
            for (uint32_t i = 0u; i < TT_DS41_HEAD_DIM; ++i) {
                kvb[i] = q38_f32_to_bf16(kv[i]);
            }
            FENCE_L1();
            noc_write_async(g_cfg.dram_coord[slot & 7u], ring_t + (slot >> 3) * 1024u, TT_DS41_L1_W_STAGE_ADDR + 0x1000u,
                            1024u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        } else {
            const uint32_t t = g_cfg.helper_idx - T;
            float *qa = (float *)TT_DS41_L1_W_STAGE_ADDR;
            for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                const float *g = ag + cc * kStep1 * T * 16u;
                for (uint32_t s = 0u; s < kWaQ; ++s) {
                    const float *sr = g + (s * T + t) * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        qa[cc * TT_DS41_Q_LORA_CHIP + s * 16u + l] = sr[l];
                    }
                }
            }
            const float rq = ds41_rms_scale(qa, TT_DS41_Q_LORA, 1.0f / float(TT_DS41_Q_LORA), eps);
            const float *wqn = misc + TT_DS41_ATT_MISC_QN;
            uint16_t *qb = (uint16_t *)(TT_DS41_L1_W_STAGE_ADDR + 0x2000u);
            for (uint32_t i = 0u; i < TT_DS41_Q_LORA; ++i) {
                qb[i] = q38_f32_to_bf16(qa[i] * rq * wqn[i]);
            }
            FENCE_L1();
            round_contribute(TT_DS41_L1_W_STAGE_ADDR + 0x2000u, TT_DS41_L1_ATT_PVPART_ADDR + t * (TT_DS41_Q_LORA * 2u),
                             TT_DS41_Q_LORA * 2u, g_cfg.helper_idx, seq);
        }
        wait_round(seq);
    } else if (root) {
        round_collect(2u * T, seq);
        uint32_t *xz = (uint32_t *)TT_BM_L1_X_ACT_ADDR;
        for (uint32_t i = 0u; i < (TT_DS41_Q_LORA / 16u) * 64u; ++i) {
            xz[i] = 0u;
        }
        for (uint32_t t = 0u; t < T; ++t) {
            const uint32_t *sr = (const uint32_t *)(TT_DS41_L1_ATT_PVPART_ADDR + t * (TT_DS41_Q_LORA * 2u));
            for (uint32_t kt = 0u; kt < TT_DS41_Q_LORA / 16u; ++kt) {
                uint32_t *dr = (uint32_t *)((uint16_t *)TT_BM_L1_X_ACT_ADDR + (kt * 8u + t) * 16u);
                for (uint32_t w = 0u; w < 8u; ++w) {
                    dr[w] = sr[kt * 8u + w];
                }
            }
        }
        if (ix_src) {
            const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR;
            constexpr float kW = 0.015625f;
            for (uint32_t t = 0u; t < T; ++t) {
                float *ws = (float *)(kIxWSave + t * 128u);
                for (uint32_t i = 0u; i < TT_DS41_INDEX_HEADS; ++i) {
                    const uint32_t s = 44u + (i >> 4), l = i & 15u;
                    ws[i] = ag[(s * T + t) * 16u + l] * kW;
                }
            }
        }
        FENCE_L1();
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, (TT_DS41_Q_LORA / 16u) * 256u);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 2b: Compressor + 16-helper parallel ix_wk + cmp_snap (only on the 8 kv_src layers)
    if (kv_src) {
        for (uint32_t t = 0u; t < T; ++t) {
            const uint32_t pos_t = ds41_ver_pos(v, t);
            const Ds41AttnDesc a_slot = ds41_ver_attn_for(a, gd, v, t);
            const float *csg_t = ds41_ver_rope(t, a.ratio == 2u ? 2u : 1u);
            const bool cmp_done = (a.ratio == 1u || (pos_t & 1u) == 1u);
            const bool do_ixk = cmp_done && ix_src;
            ++g_round;
            seq = g_round;
            if (helper && do_ixk && g_cfg.helper_idx < 16u) {
                const uint32_t k = g_cfg.helper_idx;
                const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR;
                float *ckv = (float *)(TT_DS41_L1_W_STAGE_ADDR + 0x0000u);
                float *csc = (float *)(TT_DS41_L1_W_STAGE_ADDR + 0x0800u);
                float *st = (float *)(TT_DS41_L1_W_STAGE_ADDR + 0x1000u);
                float *lat = (float *)(TT_DS41_L1_W_STAGE_ADDR + 0x3000u);
                uint16_t *wk = (uint16_t *)(TT_DS41_L1_W_STAGE_ADDR + 0x4000u);
                float *kout = (float *)(TT_DS41_L1_W_STAGE_ADDR + 0x6000u);
                if (a.ratio == 2u) {
                    noc_read_async(g_cfg.dram_coord[0], a_slot.state_dram, TT_DS41_L1_W_STAGE_ADDR + 0x1000u, TT_DS41_CMP_STATE_BYTES,
                                   ID_SYNC);
                }
                noc_read_async(g_cfg.dram_coord[0], a.ixk_dram + (k * 8u) * TT_DS41_HEAD_DIM * 2u, TT_DS41_L1_W_STAGE_ADDR + 0x4000u,
                               8u * TT_DS41_HEAD_DIM * 2u, ID_SYNC);
                const uint32_t ns = a.cmp_n;
                for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                    const float *g = ag + cc * kStep1 * T * 16u;
                    for (uint32_t s = 0u; s < ns; ++s) {
                        const float *sr = g + ((kWa + s) * T + t) * 16u;
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            float *dst = (s < 8u) ? (ckv + cc * 128u + s * 16u + l) : (csc + cc * 128u + (s - 8u) * 16u + l);
                            *dst = sr[l];
                        }
                    }
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);
                if (a.ratio == 2u) {
                    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                        st[TT_DS41_HEAD_DIM + d] = ckv[d];
                        st[3u * TT_DS41_HEAD_DIM + d] = csc[d];
                    }
                    ds41_cmp_pool2(st, st + 2u * TT_DS41_HEAD_DIM, lat);
                } else {
                    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                        lat[d] = ckv[d];
                    }
                }
                const float r = ds41_rms_scale(lat, TT_DS41_HEAD_DIM, 1.0f / float(TT_DS41_HEAD_DIM), eps);
                const float *cn = misc + TT_DS41_ATT_MISC_CMPN;
                for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                    lat[d] = lat[d] * r * cn[d];
                }
                for (uint32_t i = 0u; i < 8u; ++i) {
                    float acc = 0.0f;
                    const uint16_t *wr = wk + i * TT_DS41_HEAD_DIM;
                    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                        acc = acc + lat[d] * q38_bf16_to_f32(wr[d]);
                    }
                    kout[i] = acc;
                }
                FENCE_L1();
                round_contribute(TT_DS41_L1_W_STAGE_ADDR + 0x6000u, kKeyL1 + k * 32u, 32u, k, seq);
                wait_round(seq);
            } else if (root) {
                const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR;
                float *ckv = (float *)TT_DS41_L1_ROOT_VEC_ADDR + TT_DS41_Q_LORA + TT_DS41_HEAD_DIM;
                float *csc = ckv + TT_DS41_HEAD_DIM;
                const uint32_t ns = a.cmp_n;
                for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                    const float *g = ag + cc * kStep1 * T * 16u;
                    for (uint32_t s = 0u; s < ns; ++s) {
                        const float *sr = g + ((kWa + s) * T + t) * 16u;
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            float *dst = (s < 8u) ? (ckv + cc * 128u + s * 16u + l) : (csc + cc * 128u + (s - 8u) * 16u + l);
                            *dst = sr[l];
                        }
                    }
                }
                auto *mw = (uint32_t *)TT_DS41_L1_ATT_MISC_ADDR;
                const auto *csgw = (const uint32_t *)csg_t;
                for (uint32_t i = 0u; i < TT_DS41_ROPE_DIM; ++i) {
                    mw[TT_DS41_ATT_MISC_CSG + i] = csgw[i];
                }
                Ds41AttnDesc a_t = a_slot;
                a_t.pos = pos_t;
                if (!do_ixk) {
                    ds41_attn_compress_root(a_t, ckv, csc);
                } else {
                    float *lat = (float *)TT_DS41_L1_ROOT_VEC_ADDR + 2816u;
                    if (a.ratio == 2u) {
                        float *st = (float *)TT_DS41_L1_ROOT_STATE_ADDR;
                        noc_read_async(g_cfg.dram_coord[0], a_slot.state_dram, TT_DS41_L1_ROOT_STATE_ADDR, TT_DS41_CMP_STATE_BYTES,
                                       ID_SYNC);
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                        for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                            st[TT_DS41_HEAD_DIM + d] = ckv[d];
                            st[3u * TT_DS41_HEAD_DIM + d] = csc[d];
                        }
                        ds41_cmp_pool2(st, st + 2u * TT_DS41_HEAD_DIM, lat);
                    } else {
                        for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                            lat[d] = ckv[d];
                        }
                    }
                    const float r = ds41_rms_scale(lat, TT_DS41_HEAD_DIM, 1.0f / float(TT_DS41_HEAD_DIM), eps);
                    const float *cn = misc + TT_DS41_ATT_MISC_CMPN;
                    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                        lat[d] = lat[d] * r * cn[d];
                    }
                    ds41_rope_tail(lat, csg_t, false);
                    uint16_t *lb = (uint16_t *)TT_DS41_L1_ATT_OUT_ADDR;
                    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                        lb[d] = q38_f32_to_bf16(lat[d]);
                    }
                    FENCE_L1();
                    const uint32_t row = pos_t / a.ratio;
                    noc_write_async(g_cfg.dram_coord[row & 7u], a_slot.ckv_dram + (row >> 3) * 1024u, TT_DS41_L1_ATT_OUT_ADDR, 1024u,
                                    ID_SYNC);
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    round_collect(16u, seq);
                    if (a.ratio == 2u) {
                        FENCE_L1();
                        noc_write_async(g_cfg.dram_coord[0], a_slot.state_dram, TT_DS41_L1_ROOT_STATE_ADDR, TT_DS41_CMP_STATE_BYTES,
                                        ID_SYNC);
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                    }
                    float *key = (float *)kKeyL1;
                    const float rk = ds41_rms_scale(key, TT_DS41_INDEX_DIM, 1.0f / float(TT_DS41_INDEX_DIM), eps);
                    const float *kn = misc + TT_DS41_ATT_MISC_IXKN;
                    for (uint32_t i = 0u; i < TT_DS41_INDEX_DIM; ++i) {
                        key[i] = key[i] * rk * kn[i];
                    }
                    ds41_rope_tail128(key, csg_t);
                    uint16_t *kb = (uint16_t *)TT_DS41_L1_ATT_OUT_ADDR;
                    for (uint32_t i = 0u; i < TT_DS41_INDEX_DIM; ++i) {
                        kb[i] = q38_f32_to_bf16(key[i]);
                    }
                    FENCE_L1();
                    noc_write_async(g_cfg.dram_coord[row & 7u], a_slot.ik_dram + (row >> 3) * 256u, TT_DS41_L1_ATT_OUT_ADDR, 256u,
                                    ID_SYNC);
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                }
                if (do_bak && a.ratio == 2u) {
                    FENCE_L1();
                    noc_write_async(g_cfg.dram_coord[0], cmp_snap_layer + t * TT_DS41_CMP_STATE_BYTES, TT_DS41_L1_ROOT_STATE_ADDR,
                                    TT_DS41_CMP_STATE_BYTES, ID_SYNC);
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                }
                round_release(seq);
            } else {
                wait_round(seq);
            }
        }
    }
    ds41_prof(DS41_PD_A2);

    // 3: Batched wq_b (512 strips, K = 1280, rows = T) -> v.q_scr_dram ([T][16][512] F32 on ch 0)
    constexpr uint32_t kQb = TT_DS41_HEADS_CHIP * TT_DS41_HEAD_DIM / 16u;
    ++g_round;
    seq = g_round;
    if (helper) {
        ds41_ver_mv_helpers(a.wqb_dram, TT_DS41_Q_LORA, kQb, TT_Q38_WFMT_BFP8, a.wqb_sb, TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, kQb,
                            v.q_scr_dram, T, true, true);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(g_cfg.num_helpers, seq);
        round_release(seq);
    } else {
        wait_round(seq);
    }
    ds41_prof(DS41_PD_A3);

    // 3b-q: Batched ix_wq_b once if any token in 0..T-1 needs scoring (n_cmp = (pos + 1) / ratio, exact match to ds41_attn_layer)
    uint32_t max_pos = 0u;
    for (uint32_t t = 0u; t < T; ++t) {
        const uint32_t pt = ds41_ver_pos(v, t);
        if (pt > max_pos) max_pos = pt;
    }
    const bool any_scored = ix_src && (((max_pos + 1u) / a.ratio) > TT_DS41_INDEX_TOPK);
    if (any_scored) {
        const uint32_t kIxqStride = 64u * T * 64u;                        // 4 KB * T per chip (<= 24 KB)
        ++g_round;
        seq = g_round;
        if (helper) {
            const Ds41MvSeg sg = {a.ixq_dram, a.ixq_sb, TT_Q38_WFMT_BF16, TT_DS41_Q_LORA, TT_BM_L1_X_ACT_ADDR, 64u, 0u};
            ds41_ver_mv_segs(&sg, 1u, TT_BM_L1_SUB_BUF_ADDR + c * kIxqStride, T);
            round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
            wait_round(seq);
        } else if (root) {
            round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, kIxqStride, seq);
            // Repack [4 chips][64 strips][T][16] -> v.ixq_scr_dram [T][4 chips][1024] F32 (16 KB/tok)
            // Use ATT_PVPART_ADDR (SUB_BUF + 0x20000) which is strictly above ag (<= 96 KB = 0x18000).
            static_assert(4u * 64u * TT_DS41_MAX_VER * 64u <= TT_DS41_L1_ATT_PVPART_ADDR - TT_BM_L1_SUB_BUF_ADDR);
            const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR;
            for (uint32_t t = 0u; t < T; ++t) {
                float *dst = (float *)TT_DS41_L1_ATT_PVPART_ADDR;
                for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                    const float *g = ag + cc * 64u * T * 16u;
                    for (uint32_t s = 0u; s < 64u; ++s) {
                        const float *sr = g + (s * T + t) * 16u;
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            dst[cc * 1024u + s * 16u + l] = sr[l];
                        }
                    }
                }
                FENCE_L1();
                noc_write_async(g_cfg.dram_coord[0], v.ixq_scr_dram + t * 16384u, TT_DS41_L1_ATT_PVPART_ADDR, 16384u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
        } else {
            wait_round(seq);
        }
        ds41_prof(DS41_PD_A3B_Q);
    }

    // 3b: Per-token exact sparse top-k selection on ix_src layers -> saved in VER_TOPK[0..T-1]
    if (ix_src) {
        for (uint32_t t = 0u; t < T; ++t) {
            const uint32_t pos_t = ds41_ver_pos(v, t);
            const float *cs_t = ds41_ver_rope(t, 1u);
            const uint32_t n_cmp = (pos_t + 1u) / a.ratio;
            const bool scored_t = n_cmp > TT_DS41_INDEX_TOPK;
            Ds41AttnDesc a_t = ds41_ver_attn_for(a, gd, v, t);
            a_t.pos = pos_t;
            a_t.cmask_dram = v.cmask_ver_dram + t * (TT_DS41_CAND_BLOCKS * 4u);
            ++g_round;
            seq = g_round;
            if (root) {
                const uint32_t *ws = (const uint32_t *)(kIxWSave + t * 128u);
                uint32_t *wd = (uint32_t *)(TT_DS41_L1_ATT_MISC_ADDR + TT_DS41_ATT_MISC_W * 4u);
                for (uint32_t i = 0u; i < TT_DS41_INDEX_HEADS; ++i) {
                    wd[i] = ws[i];
                }
                mcast_all_src_dst(TT_DS41_L1_ATT_MISC_ADDR + TT_DS41_ATT_MISC_W * 4u,
                                  TT_DS41_L1_ATT_MISC_ADDR + TT_DS41_ATT_MISC_W * 4u, 128u);
                if (scored_t) {
                    noc_read_async(g_cfg.dram_coord[0], v.ixq_scr_dram + t * 16384u, TT_DS41_L1_ATT_IXQ_AG_ADDR, 16384u, ID_SYNC);
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    mcast_all_src_dst(TT_DS41_L1_ATT_IXQ_AG_ADDR, TT_DS41_L1_ATT_IXQ_AG_ADDR, 16384u);
                } else {
                    ds41_attn_select_root(n_cmp, false);
                }
                round_release(seq);
            } else {
                wait_round(seq);
            }
            if (scored_t) {
                ds41_attn_step3b_score_merge(a_t, n_cmp, cs_t);
            }
            {
                const uint32_t *src = (const uint32_t *)TT_DS41_L1_ATT_TOPK_ADDR;
                uint32_t *dst = (uint32_t *)(TT_DS41_L1_VER_TOPK_ADDR + t * 2112u);
                for (uint32_t i = 0u; i < 528u; ++i) {
                    dst[i] = src[i];
                }
            }
        }
    }

    // 4 + 5 + 6-repack (FUSED KV-SHARED MULTI-QUERY ATTENTION):
    // Shares window + deduplicated union compressed KV reads across T_sub queries in 1 shot (reads every K and V row ONCE!),
    // and writes 4c+4d outputs directly into Root's X_ACT in wo_a's [2 grp][256 kt][8][16] BF16 layout (skipping o_scr_dram!).
    constexpr uint32_t kUnionBase = TT_DS41_L1_ATT_TOPK_ADDR;             // SUB_BUF + 0x58000 (16 KB free up to ATT_MISC 0x5C000)
    constexpr uint32_t kUnionRows = kUnionBase + 16u;                     // u32[<=1024] (4 KB)
    constexpr uint32_t kUnionMask = kUnionBase + 0x1400u;                 // u8[<=1024]  (1 KB)
    constexpr uint32_t kSubCap = TT_DS41_L1_ATT_TOPK_ADDR - TT_BM_L1_SUB_BUF_ADDR; // 360,448 B (0x58000)
    static_assert(kUnionMask + 1024u <= TT_DS41_L1_ATT_MISC_ADDR);
    if (root) {
        uint32_t *xz = (uint32_t *)TT_BM_L1_X_ACT_ADDR;
        for (uint32_t i = 0u; i < 32768u; ++i) {
            xz[i] = 0u;
        }
    }
    constexpr float kScale = 0.044194173824159216f;
    for (uint32_t t0 = 0u; t0 < T;) {
        // Root builds union KV table for [t0 .. t0 + T_sub - 1], shrinking T_sub if union exceeds L1 budget (T_sub=1 always fits).
        const Ds41AttnDesc a_sub = ds41_ver_attn_for(a, gd, v, t0);
        ++g_round;
        seq = g_round;
        if (root) {
            uint32_t T_sub = multi ? 1u : (T - t0), nu_ckv = 0u, nw_all = 0u, w_start_0 = 0u;
            const uint32_t pos_0 = ds41_ver_pos(v, t0);
            uint32_t *u_ckv = (uint32_t *)kUnionRows;
            uint8_t *u_mask = (uint8_t *)kUnionMask;
            for (;;) {
                w_start_0 = (pos_0 + 1u > TT_DS41_WINDOW) ? (pos_0 + 1u - TT_DS41_WINDOW) : 0u;
                nw_all = (pos_0 + T_sub) - w_start_0;
                nu_ckv = 0u;
                if (compressed) {
                    uint32_t ptr[TT_DS41_MAX_VER] = {}, len[TT_DS41_MAX_VER] = {};
                    const uint32_t *lst[TT_DS41_MAX_VER];
                    for (uint32_t lt = 0u; lt < T_sub; ++lt) {
                        const uint32_t *tk = (const uint32_t *)(TT_DS41_L1_VER_TOPK_ADDR + (t0 + lt) * 2112u);
                        len[lt] = tk[0];
                        lst[lt] = tk + 1u;
                    }
                    for (;;) {
                        uint32_t mn = 0xFFFFFFFFu;
                        for (uint32_t lt = 0u; lt < T_sub; ++lt) {
                            if (ptr[lt] < len[lt] && lst[lt][ptr[lt]] < mn) {
                                mn = lst[lt][ptr[lt]];
                            }
                        }
                        if (mn == 0xFFFFFFFFu) {
                            break;
                        }
                        uint8_t msk = 0u;
                        for (uint32_t lt = 0u; lt < T_sub; ++lt) {
                            if (ptr[lt] < len[lt] && lst[lt][ptr[lt]] == mn) {
                                msk |= uint8_t(1u << lt);
                                ++ptr[lt];
                            }
                        }
                        if (nu_ckv < 1024u) {
                            u_ckv[nu_ckv] = mn;
                            u_mask[nu_ckv] = msk;
                        }
                        ++nu_ckv;
                    }
                }
                const uint32_t n_tot_try = nw_all + nu_ckv;
                const uint32_t n_kc_try = (n_tot_try + 7u) / 8u;
                const uint32_t n_pv_try = (n_tot_try + 127u) / 128u;
                const uint32_t q_b = T_sub * 16384u;
                const uint32_t p_b = T_sub * TT_DS41_HEADS_CHIP * (n_pv_try * 256u + 64u);
                const uint32_t sc_b0 = (q_b > p_b) ? q_b : p_b;
                const uint32_t sc_b = T_sub * n_kc_try * 512u;
                if (T_sub == 1u || (nu_ckv <= 1024u && n_kc_try <= g_cfg.num_helpers && n_tot_try <= 896u && sc_b0 + sc_b <= kSubCap)) {
                    break;
                }
                T_sub = (T_sub + 1u) >> 1;
            }
            uint32_t *hdr = (uint32_t *)kUnionBase;
            hdr[0] = T_sub;
            hdr[1] = nu_ckv;
            hdr[2] = nw_all;
            hdr[3] = w_start_0;
            FENCE_L1();
            mcast_all_src_dst(kUnionBase, kUnionBase, compressed ? 0x1800u : 64u);
            round_release(seq);
        } else {
            wait_round(seq);
        }
        const uint32_t *uhdr = (const uint32_t *)kUnionBase;
        const uint32_t T_sub = uhdr[0], nu_ckv = uhdr[1], nw_all = uhdr[2], w_start_0 = uhdr[3];
        const uint32_t *u_ckv = (const uint32_t *)kUnionRows;
        const uint8_t *u_mask = (const uint8_t *)kUnionMask;
        const uint32_t n_tot = nw_all + nu_ckv;
        const uint32_t n_kc = (n_tot + 7u) / 8u;
        const uint32_t n_pv_blk = (n_tot + 127u) / 128u;
        const uint32_t q_bytes = T_sub * 16384u;
        const uint32_t p_row_bytes = n_pv_blk * 256u + 64u;
        const uint32_t p_tok_bytes = TT_DS41_HEADS_CHIP * p_row_bytes;
        const uint32_t p_bytes = T_sub * p_tok_bytes;
        const uint32_t sc_base = (q_bytes > p_bytes) ? q_bytes : p_bytes;
        const uint32_t sc_stride = n_kc * 512u;

        auto win_addr_mq = [&](uint32_t idx, uint32_t off, uint32_t &ch, uint32_t &addr) {
            const uint32_t w_abs = w_start_0 + idx;
            if (!multi && T > 1u && w_abs < v.p0 && w_abs + TT_DS41_WINDOW >= v.p0 && w_abs + TT_DS41_WINDOW < v.p0 + T) {
                const uint32_t u = w_abs + TT_DS41_WINDOW - v.p0;
                ch = 0u;
                addr = ring_bak_layer + u * 1024u + off;
                return;
            }
            const uint32_t slot = w_abs % TT_DS41_WINDOW;
            ch = slot & 7u;
            addr = a_sub.ring_dram + (slot >> 3) * 1024u + off;
        };

        // 4p: 32 helpers read q_scr_dram directly for all T_sub tokens, apply RoPE, pack Q_strip[0..T_sub-1] -> SUB_BUF
        ++g_round;
        seq = g_round;
        if (helper && g_cfg.helper_idx < 32u) {
            const uint32_t hh = g_cfg.helper_idx;
            for (uint32_t lt = 0u; lt < T_sub; ++lt) {
                const uint32_t t = t0 + lt;
                const float *cs_t = ds41_ver_rope(t, compressed ? 1u : 0u);
                for (uint32_t row = 0u; row < TT_DS41_HEADS_CHIP; ++row) {
                    noc_read_async(g_cfg.dram_coord[0], v.q_scr_dram + t * 32768u + row * 2048u + hh * 64u,
                                   TT_DS41_L1_W_STAGE_ADDR + row * 64u, 64u, ID_SYNC);
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);
                const float *qraw = (const float *)TT_DS41_L1_W_STAGE_ADDR;
                uint16_t *tile = (uint16_t *)(TT_DS41_L1_GEN_SCRATCH_ADDR + lt * 512u);
                for (uint32_t row = 0u; row < TT_DS41_HEADS_CHIP; ++row) {
                    float vv[16];
                    const float *src = qraw + row * 16u;
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        vv[i] = src[i];
                    }
                    if (hh >= 28u) {
                        const float *cst = cs_t + (hh - 28u) * 16u;
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const float a0 = vv[2u * j], b0 = vv[2u * j + 1u];
                            const float cc = cst[2u * j], ss = cst[2u * j + 1u];
                            vv[2u * j] = a0 * cc - b0 * ss;
                            vv[2u * j + 1u] = a0 * ss + b0 * cc;
                        }
                    }
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        tile[(i >> 1) * 32u + (i & 1u) * 16u + row] = q38_f32_to_bf16(vv[i]);
                    }
                }
                FENCE_L1();
                noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + lt * 16384u + hh * 512u,
                                TT_DS41_L1_GEN_SCRATCH_ADDR + lt * 512u, 512u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            round_contribute(0u, 0u, 0u, hh, seq);
            wait_round(seq);
        } else if (root) {
            round_collect(32u, seq);
            mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_SUB_BUF_ADDR, q_bytes);
            round_release(seq);
        } else {
            wait_round(seq);
        }

        // 4a: KV-shared FPU QK — read 8 K rows ONCE, pack kKx ONCE, score all T_sub Q_strips!
        ++g_round;
        seq = g_round;
        if (helper && g_cfg.helper_idx < n_kc) {
            const uint32_t hh = g_cfg.helper_idx, r0 = hh * 8u;
            const uint32_t cn = (n_tot - r0 < 8u) ? (n_tot - r0) : 8u;
            for (uint32_t j = 0u; j < cn; ++j) {
                const uint32_t idx = r0 + j;
                uint32_t ch, addr;
                if (idx < nw_all) {
                    win_addr_mq(idx, 0u, ch, addr);
                } else {
                    const uint32_t r = u_ckv[idx - nw_all];
                    ch = r & 7u;
                    addr = a_sub.ckv_dram + (r >> 3) * 1024u;
                }
                noc_read_async(g_cfg.dram_coord[ch], addr, TT_DS41_L1_W_STAGE_ADDR + j * 1024u, 1024u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            constexpr uint32_t kKx = TT_DS41_L1_W_STAGE_ADDR + 0x4000u;
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t *src = (const uint32_t *)(TT_DS41_L1_W_STAGE_ADDR + j * 1024u);
                for (uint32_t kt = 0u; kt < 32u; ++kt) {
                    uint32_t *dst = (uint32_t *)(kKx + (kt * 8u + j) * 32u);
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        dst[w] = (j < cn) ? src[kt * 8u + w] : 0u;
                    }
                }
            }
            FENCE_L1();
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(TT_Q38_WFMT_BF16, 32u, kKx, true, false);
            for (uint32_t lt = 0u; lt < T_sub; ++lt) {
                const uint32_t out_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + lt * 512u;
                mvmul_strip_groups<true>(TT_BM_L1_SUB_BUF_ADDR + lt * 16384u, kKx, 32u * 256u, out_l1, 512u, 32u,
                                         TT_Q38_WFMT_BF16, cn);
                noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + sc_base + lt * sc_stride + hh * 512u, out_l1, 512u,
                                ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            round_contribute(0u, 0u, 0u, hh, seq);
            wait_round(seq);
        } else if (root) {
            round_collect(n_kc, seq);
            mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR + sc_base, TT_BM_L1_SUB_BUF_ADDR + sc_base, T_sub * sc_stride);
            round_release(seq);
        } else {
            wait_round(seq);
        }

        // 4b: 16 * T_sub parallel helpers compute exact causal softmax + sink -> P[0..T_sub-1] at SUB_BUF + 0
        ++g_round;
        seq = g_round;
        if (helper && g_cfg.helper_idx < TT_DS41_HEADS_CHIP * T_sub) {
            const uint32_t h_idx = g_cfg.helper_idx, lt = h_idx >> 4, hh = h_idx & 15u;
            const uint32_t pos_t = ds41_ver_pos(v, t0 + lt);
            const uint32_t w_start_t = (pos_t + 1u > TT_DS41_WINDOW) ? (pos_t + 1u - TT_DS41_WINDOW) : 0u;
            const uint32_t lo_w = w_start_t - w_start_0;
            const uint32_t hi_w = (pos_t + 1u) - w_start_0;
            const float *sc_all = (const float *)(TT_BM_L1_SUB_BUF_ADDR + sc_base + lt * sc_stride);
            const float sink = misc[TT_DS41_ATT_MISC_SINK + c * TT_DS41_HEADS_CHIP + hh];
            float *sv = (float *)TT_DS41_L1_W_STAGE_ADDR;
            float m = sink;
            for (uint32_t r = 0u; r < n_tot; ++r) {
                const bool on = (r < nw_all) ? (r >= lo_w && r < hi_w) : (((u_mask[r - nw_all] >> lt) & 1u) != 0u);
                if (on) {
                    const float vv = sc_all[r * 16u + hh] * kScale;
                    sv[r] = vv;
                    m = vv > m ? vv : m;
                }
            }
            float den = q38_expf(sink - m);
            constexpr uint32_t kPout = TT_DS41_L1_W_STAGE_ADDR + 0x2000u;
            uint16_t *pr = (uint16_t *)kPout;
            for (uint32_t r = 0u; r < n_tot; ++r) {
                const bool on = (r < nw_all) ? (r >= lo_w && r < hi_w) : (((u_mask[r - nw_all] >> lt) & 1u) != 0u);
                if (on) {
                    const uint16_t pb = q38_f32_to_bf16(q38_expf(sv[r] - m));
                    pr[r] = pb;
                    den = den + q38_bf16_to_f32(pb);
                } else {
                    pr[r] = 0u;
                }
            }
            const uint32_t n_pad = n_pv_blk * 128u;
            for (uint32_t r = n_tot; r < n_pad; ++r) {
                pr[r] = 0u;
            }
            *(float *)(kPout + n_pv_blk * 256u) = q38_recipf(den);
            FENCE_L1();
            round_contribute(kPout, TT_BM_L1_SUB_BUF_ADDR + (lt * TT_DS41_HEADS_CHIP + hh) * p_row_bytes, p_row_bytes, h_idx, seq);
            wait_round(seq);
        } else if (root) {
            round_collect(TT_DS41_HEADS_CHIP * T_sub, seq);
            mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_SUB_BUF_ADDR, p_bytes);
            round_release(seq);
        } else {
            wait_round(seq);
        }
        // 4c: 16 * n_pv_blk (<= 112) parallel helpers — 64-byte-aligned 64 B V reads ONCE per blk, FPU PV across all T_sub tokens -> 8-ch v.o_scr_dram
        ++g_round;
        seq = g_round;
        if (helper && g_cfg.helper_idx < 16u * n_pv_blk) {
            const uint32_t hh = g_cfg.helper_idx, sl16 = hh / n_pv_blk, blk = hh % n_pv_blk;
            const uint32_t r0 = blk * 128u, cn = (n_tot - r0 < 128u) ? (n_tot - r0) : 128u;
            uint32_t rd = 0u;
            for (uint32_t k = 0u; k < cn; ++k) {
                const uint32_t idx = r0 + k;
                uint32_t ch, addr;
                if (idx < nw_all) {
                    win_addr_mq(idx, sl16 * 64u, ch, addr);
                } else {
                    const uint32_t r = u_ckv[idx - nw_all];
                    ch = r & 7u;
                    addr = a_sub.ckv_dram + (r >> 3) * 1024u + sl16 * 64u;
                }
                if (++rd == 64u) {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    rd = 1u;
                }
                noc_read_async(g_cfg.dram_coord[ch], addr, TT_DS41_L1_W_STAGE_ADDR + k * 64u, 64u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t k = cn; k < 128u; ++k) {
                uint32_t *z = (uint32_t *)(TT_DS41_L1_W_STAGE_ADDR + k * 64u);
                for (uint32_t w = 0u; w < 16u; ++w) {
                    z[w] = 0u;
                }
            }
            constexpr uint32_t kVt = TT_DS41_L1_W_STAGE_ADDR + 0x4000u;   // 8 KB: 2 BF16 strips [16][128]
            constexpr uint32_t kPx = TT_DS41_L1_W_STAGE_ADDR + 0x8000u;   // 4 KB: [2][8][8][16] BF16
            const uint16_t *vraw = (const uint16_t *)TT_DS41_L1_W_STAGE_ADDR;
            uint16_t *vt = (uint16_t *)kVt;
            for (uint32_t di = 0u; di < 2u; ++di) {
                uint16_t *vs = vt + di * (8u * 256u);
                for (uint32_t k = 0u; k < 128u; ++k) {
                    const uint32_t *src = (const uint32_t *)(vraw + k * 32u + di * 16u);
                    uint32_t *dst = (uint32_t *)(vs + (k >> 4) * 256u + ((k & 15u) >> 1) * 32u + (k & 1u) * 16u);
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        dst[w] = src[w];
                    }
                }
            }
            FENCE_L1();
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(TT_Q38_WFMT_BF16, 8u, kPx, true, false);
            uint16_t *px = (uint16_t *)kPx;
            const uint32_t d_ch = sl16 & 7u;
            const uint32_t d_base = v.o_scr_dram + (((sl16 >> 3) * 7u + blk) * TT_DS41_MAX_VER) * 2048u;
            for (uint32_t lt = 0u; lt < T_sub; ++lt) {
                for (uint32_t hd = 0u; hd < TT_DS41_HEADS_CHIP; ++hd) {
                    const uint16_t *pr = (const uint16_t *)(TT_BM_L1_SUB_BUF_ADDR + (lt * TT_DS41_HEADS_CHIP + hd) * p_row_bytes) + r0;
                    for (uint32_t kt = 0u; kt < 8u; ++kt) {
                        uint32_t *dst = (uint32_t *)(px + (((hd >> 3) * 8u + kt) * 8u + (hd & 7u)) * 16u);
                        const uint32_t *src = (const uint32_t *)(pr + kt * 16u);
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            dst[w] = src[w];
                        }
                    }
                }
                FENCE_L1();
                const uint32_t out_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + (lt & 3u) * 2048u;
                if (lt >= 4u) {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                }
                for (uint32_t di = 0u; di < 2u; ++di) {
                    mvmul_strip_groups<true>(kVt + di * 4096u, kPx, 8u * 256u, out_l1 + di * 1024u, 512u, 8u, TT_Q38_WFMT_BF16,
                                             TT_DS41_HEADS_CHIP);
                }
                noc_write_async(g_cfg.dram_coord[d_ch], d_base + lt * 2048u, out_l1, 2048u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            round_contribute(0u, 0u, 0u, hh, seq);
            wait_round(seq);
        } else if (root) {
            round_collect(16u * n_pv_blk, seq);
            round_release(seq);
        } else {
            wait_round(seq);
        }
        ds41_prof(DS41_PD_A4);

        // 4d: 32 helpers reduce PV partials from 8-ch v.o_scr_dram, scale + inv-RoPE, and write straight into Root's wo_a X_ACT!
        ++g_round;
        seq = g_round;
        if (helper && g_cfg.helper_idx < 32u) {
            const uint32_t hh = g_cfg.helper_idx, sl16 = hh >> 1, di = hh & 1u;
            const uint32_t d_ch = sl16 & 7u;
            for (uint32_t lt = 0u; lt < T_sub; ++lt) {
                for (uint32_t blk = 0u; blk < n_pv_blk; ++blk) {
                    const uint32_t d_addr = v.o_scr_dram + (((sl16 >> 3) * 7u + blk) * TT_DS41_MAX_VER + lt) * 2048u + di * 1024u;
                    noc_read_async(g_cfg.dram_coord[d_ch], d_addr, TT_DS41_L1_W_STAGE_ADDR + (lt * n_pv_blk + blk) * 1024u, 1024u,
                                   ID_SYNC);
                }
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            const float *pv_all = (const float *)TT_DS41_L1_W_STAGE_ADDR;
            uint16_t *ob_buf = (uint16_t *)(TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE);
            for (uint32_t hd = 0u; hd < TT_DS41_HEADS_CHIP; ++hd) {
                for (uint32_t lt = 0u; lt < T_sub; ++lt) {
                    const float rden = *(const float *)(TT_BM_L1_SUB_BUF_ADDR + (lt * TT_DS41_HEADS_CHIP + hd) * p_row_bytes +
                                                        n_pv_blk * 256u);
                    const float *pv = pv_all + lt * n_pv_blk * 256u;
                    float ov[16];
                    for (uint32_t e = 0u; e < 16u; ++e) {
                        float acc = pv[hd * 16u + e];
                        for (uint32_t blk = 1u; blk < n_pv_blk; ++blk) {
                            acc = acc + pv[blk * 256u + hd * 16u + e];
                        }
                        ov[e] = acc * rden;
                    }
                    if (hh >= 28u) {
                        const float *cst = ds41_ver_rope(t0 + lt, compressed ? 1u : 0u) + (hh - 28u) * 16u;
                        for (uint32_t i = 0u; i < 8u; ++i) {
                            const float a0 = ov[2u * i], b0 = ov[2u * i + 1u];
                            const float cc = cst[2u * i], ss = -cst[2u * i + 1u];
                            ov[2u * i] = a0 * cc - b0 * ss;
                            ov[2u * i + 1u] = a0 * ss + b0 * cc;
                        }
                    }
                    uint16_t *ob = ob_buf + (hd * T_sub + lt) * 16u;
                    for (uint32_t e = 0u; e < 16u; ++e) {
                        ob[e] = q38_f32_to_bf16(ov[e]);
                    }
                }
            }
            FENCE_L1();
            for (uint32_t hd = 0u; hd < TT_DS41_HEADS_CHIP; ++hd) {
                const uint32_t grp = hd >> 3, kt = (hd & 7u) * 32u + hh;
                noc_write_async(g_cfg.root_noc0, TT_BM_L1_X_ACT_ADDR + grp * 65536u + (kt * 8u + t0) * 32u,
                                TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE + hd * T_sub * 32u, T_sub * 32u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            round_contribute(0u, 0u, 0u, hh, seq);
            wait_round(seq);
        } else if (root) {
            round_collect(32u, seq);
            if (t0 + T_sub == T) {
                mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, 131072u);
            }
            round_release(seq);
        } else {
            wait_round(seq);
        }
        ds41_prof(DS41_PD_A5);
        t0 += T_sub;
    }

    constexpr uint32_t kOa = TT_DS41_O_GROUPS_CHIP * TT_DS41_O_LORA / 16u;  // 128
    const uint32_t kOaStride = kOa * T * 64u;
    ++g_round;
    seq = g_round;
    if (helper) {
        ds41_ver_mv_helpers(a.woa_dram, 4096u, kOa, TT_Q38_WFMT_BFP8, a.woa_sb, TT_BM_L1_X_ACT_ADDR,
                            TT_BM_L1_X_ACT_ADDR + 65536u, kOa / 2u, TT_BM_L1_SUB_BUF_ADDR + c * kOaStride, T, false, false);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, kOaStride, seq);
    } else {
        wait_round(seq);
    }
    ds41_prof(DS41_PD_A6);

    // 7: 64 helpers repack SUB_BUF [4 chips][128 strips][T][16] F32 -> X_ACT [512 kt][8][16] BF16 (128 KB)
    ++g_round;
    seq = g_round;
    if (helper && g_cfg.helper_idx < 64u) {
        const uint32_t hh = g_cfg.helper_idx;                             // 8 strips = 8 kt = 2,048 B in X_ACT
        const uint32_t cc = hh >> 4, s0 = (hh & 15u) * 8u;
        const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR + cc * kOa * T * 16u;
        uint16_t *dst = (uint16_t *)TT_DS41_L1_GEN_SCRATCH_ADDR;
        for (uint32_t i = 0u; i < 8u * 8u * 8u; ++i) {
            ((uint32_t *)dst)[i] = 0u;
        }
        for (uint32_t ls = 0u; ls < 8u; ++ls) {
            for (uint32_t t = 0u; t < T; ++t) {
                const float *sr = ag + ((s0 + ls) * T + t) * 16u;
                uint16_t *dr = dst + (ls * 8u + t) * 16u;
                for (uint32_t d = 0u; d < 16u; ++d) {
                    dr[d] = q38_f32_to_bf16(sr[d]);
                }
            }
        }
        FENCE_L1();
        round_contribute(TT_DS41_L1_GEN_SCRATCH_ADDR, TT_BM_L1_X_ACT_ADDR + hh * 2048u, 2048u, hh, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(64u, seq);
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, 131072u);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 8: Batched wo_b (80 strips, K = 8192, rows = T) -> token-major [4 chips][T][1280] F32 in SUB_BUF
    constexpr uint32_t kOb = TT_DS41_DIM_CHIP / 16u;                      // 80
    const uint32_t kObStride = T * TT_DS41_DIM_CHIP * 4u;
    ++g_round;
    seq = g_round;
    if (helper) {
        ds41_ver_mv_helpers(a.wob_dram, 8192u, kOb, TT_Q38_WFMT_BFP8, a.wob_sb, TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, kOb,
                            TT_BM_L1_SUB_BUF_ADDR + c * kObStride, T, true, false);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, kObStride, seq);
    } else {
        wait_round(seq);
    }
    ds41_prof(DS41_PD_A78);
}

// Unique resident expert entry across T <= 6 tokens (20 B; max 36 entries -> 720 B + 4 B count in VER_UNIQ_ADDR).
struct Ds41VerUniqRes {
    uint16_t id;
    uint16_t slot;
    uint8_t cnt;
    uint8_t pad[3];
    uint8_t tok[TT_DS41_MAX_VER];
    uint8_t pick[TT_DS41_MAX_VER];
};
static_assert(sizeof(Ds41VerUniqRes) == 20u);

// Multi-row MoE sub-block (T = 1..6):
//   - M1: 1-pass batched router (24) + shgu (72) across all T tokens.
//   - M2: Root routes T tokens, builds ascending unique resident expert table, ships batched CPU lane record via mailbox.
//   - M3: Union resident w1/w3 (1 FPU pass rows=T per unique expert against X_ACT!) + shared SwiGLU -> h_ag[4][T][7][576] BF16.
//   - M4: 1-shot all-gather of h_ag across 4 chips.
//   - M5: Helpers s < 80 sum unique resident down (ascending id, rows=cnt) + shared down (rows=T); root adds batched CPU lane -> m5_ag.
[[gnu::noinline]] static void ds41_ver_moe_layer(const Ds41MoeDesc &m, const float *bias, const Ds41VerifyDesc &v, uint32_t lane_rec,
                                                 uint32_t lane_tag, uint32_t layer, uint64_t lane_host) {
    const bool helper = !g_cfg.is_lead;
    const bool root = g_cfg.core_idx == 0u;
    const uint32_t c = g_cfg.chip_idx, T = v.T;
    constexpr uint32_t kRtr = TT_DS41_EXPERTS / 16u;                      // 24
    constexpr uint32_t kShGu = TT_DS41_MOE_GU_STRIPS;                     // 72
    constexpr uint32_t kHalf = kShGu / 2u;                                // 36
    // Disjoint from M5 y_ag (SUB_BUF + 0x00000 .. 0x1E000) and VER_MHC_PARAMS (SUB_BUF + 0x63000)
    constexpr uint32_t kHAgBase = TT_BM_L1_SUB_BUF_ADDR + 0x20000u;       // [4 chips][T][8192 B] <= 192 KB (0x20000..0x50000)
    static_assert(TT_DS41_CHIPS * TT_DS41_MAX_VER * TT_DS41_DIM_CHIP * 4u <= 0x20000u);
    static_assert(0x20000u + TT_DS41_CHIPS * TT_DS41_MAX_VER * 8192u <= 0x63000u);

    // M1: batched router (with sqrt(softplus)) + shgu (rows = T) -> strip-major SUB_BUF [96][T][16] F32 (<= 36.9 KB)
    ++g_round;
    uint32_t seq = g_round;
    if (helper) {
        const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
        const uint32_t k_tiles = TT_DS41_DIM / 16u;
        const uint32_t x_gstride = k_tiles * 256u;
        uint32_t cur_fmt = 0xFFFFFFFFu, wr_infl = 0u, i = 0u;
        for (uint32_t j = h; j < kRtr + kShGu; j += nh, ++i) {
            const uint32_t wfmt = (j < kRtr) ? TT_Q38_WFMT_BF16 : TT_Q38_WFMT_BFP8;
            if (wfmt != cur_fmt) {
                wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                mvmul_setup(wfmt, k_tiles, TT_BM_L1_X_ACT_ADDR, true, false);
                cur_fmt = wfmt;
            }
            const uint32_t s = (j < kRtr) ? j : (j - kRtr);
            const uint32_t dram = (j < kRtr) ? m.rtr_dram : m.shgu_dram;
            const uint32_t sb = (j < kRtr) ? m.rtr_sb : m.shgu_sb;
            noc_read_async(g_cfg.dram_coord[s & 7u], dram + (s >> 3) * sb, TT_DS41_L1_W_STAGE_ADDR, sb, 0u);
            noc_wait_id(NOC0_BASE, 0u);
            const uint32_t out_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + (i & 7u) * 512u;
            if (wr_infl == 8u) {
                noc_wait_id(NOC0_BASE, ID_SYNC);
                wr_infl = 0u;
            }
            mvmul_strip_groups<true>(TT_DS41_L1_W_STAGE_ADDR, TT_BM_L1_X_ACT_ADDR, x_gstride, out_l1, 512u, k_tiles, wfmt, T);
            if (j < kRtr) {
                float *r = (float *)out_l1;
                for (uint32_t t = 0u; t < T; ++t) {
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        r[t * 16u + l] = q38_sqrtf(q38_softplus(r[t * 16u + l]));
                    }
                }
                FENCE_L1();
            }
            noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + j * (T * 64u), out_l1, T * 64u, ID_SYNC);
            ++wr_infl;
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(g_cfg.num_helpers, seq);
        ds41_prof(DS41_PD_M1);
        // M2: route T tokens, build ascending unique resident list, zero h_ag, dispatch batched CPU lane mailbox
        noc_read_async(g_cfg.dram_coord[0], m.slot_dram, TT_DS41_L1_ROOT_VEC_ADDR, TT_DS41_EXPERTS * 2u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        const uint16_t *tab = (const uint16_t *)TT_DS41_L1_ROOT_VEC_ADDR;
        const float *m1 = (const float *)TT_BM_L1_SUB_BUF_ADDR;
        auto *pks = (Ds41MoePicks *)TT_DS41_L1_VER_PICKS_SRC_ADDR;
        float sc_t[TT_DS41_EXPERTS];
        uint32_t total_miss = 0u;
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t j = 0u; j < kRtr; ++j) {
                const float *sr = m1 + (j * T + t) * 16u;
                for (uint32_t l = 0u; l < 16u; ++l) {
                    sc_t[j * 16u + l] = sr[l];
                }
            }
            ds41_route_from_scores(sc_t, bias, pks[t].ids, pks[t].wts);
            pks[t].n_miss = 0u;
            for (uint32_t q = 0u; q < TT_DS41_TOP_K; ++q) {
                pks[t].slots[q] = tab[pks[t].ids[q]];
                pks[t].n_miss += (pks[t].slots[q] & TT_DS41_SLOT_MISS) ? 1u : 0u;
            }
            for (uint32_t j = 0u; j < 13u; ++j) {
                pks[t].pad[j] = 0u;
            }
            total_miss += pks[t].n_miss;
        }
        // Build unique resident expert table sorted by ascending expert id (insertion sort, <= 36 entries)
        uint32_t *ucnt_p = (uint32_t *)TT_DS41_L1_VER_UNIQ_ADDR;
        auto *uarr = (Ds41VerUniqRes *)(TT_DS41_L1_VER_UNIQ_ADDR + 16u);
        uint32_t nu = 0u;
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t q = 0u; q < TT_DS41_TOP_K; ++q) {
                if (pks[t].slots[q] & TT_DS41_SLOT_MISS) {
                    continue;
                }
                const uint16_t id = uint16_t(pks[t].ids[q]);
                const uint16_t sl = uint16_t(pks[t].slots[q]);
                uint32_t pos = 0u;
                while (pos < nu && uarr[pos].id < id) {
                    ++pos;
                }
                if (pos < nu && uarr[pos].id == id) {
                    const uint32_t k = uarr[pos].cnt++;
                    uarr[pos].tok[k] = uint8_t(t);
                    uarr[pos].pick[k] = uint8_t(q);
                } else {
                    for (uint32_t j = nu; j > pos; --j) {
                        uarr[j] = uarr[j - 1u];
                    }
                    uarr[pos].id = id;
                    uarr[pos].slot = sl;
                    uarr[pos].cnt = 1u;
                    uarr[pos].tok[0] = uint8_t(t);
                    uarr[pos].pick[0] = uint8_t(q);
                    ++nu;
                }
            }
        }
        ucnt_p[0] = nu;
        ucnt_p[1] = total_miss;
        // Zero this chip's h_ag slice so missed picks stay 0
        uint32_t *hz = (uint32_t *)(kHAgBase + c * (T * 8192u));
        for (uint32_t i = 0u; i < T * 2048u; ++i) {
            hz[i] = 0u;
        }
        mcast_all_src_dst(TT_DS41_L1_VER_PICKS_SRC_ADDR, TT_DS41_L1_VER_PICKS_ADDR, T * 128u);
        mcast_all_src_dst(TT_DS41_L1_VER_UNIQ_ADDR, TT_DS41_L1_VER_UNIQ_ADDR, 16u + nu * sizeof(Ds41VerUniqRes));
        if ((lane_host != 0ull || lane_rec != 0u) && total_miss != 0u && c == 0u) {
            uint32_t *hdr = (uint32_t *)(TT_DS41_L1_ROOT_VEC_ADDR + 1024u);
            hdr[0] = lane_tag | 0x80000000u;                              // bit 31 = batched verify mailbox record
            hdr[1] = layer;
            hdr[2] = T;
            hdr[3] = total_miss;
            for (uint32_t i = 4u; i < 16u; ++i) {
                hdr[i] = 0u;
            }
            uint32_t *pk_out = (uint32_t *)(TT_DS41_L1_ROOT_VEC_ADDR + 1088u);  // T x 64 B picks
            for (uint32_t t = 0u; t < T; ++t) {
                uint32_t *r = pk_out + t * 16u;
                r[0] = pks[t].n_miss;
                for (uint32_t q = 0u; q < TT_DS41_TOP_K; ++q) {
                    r[1u + q] = pks[t].ids[q];
                    r[7u + q] = q38_f32_to_u32(pks[t].wts[q]);
                }
                r[13] = r[14] = r[15] = 0u;
            }
            FENCE_L1();
            if (lane_host != 0ull) {
                ds41_lane_pcie_write(lane_host + 64ull, TT_DS41_L1_ROOT_VEC_ADDR + 1088u, T * 64u);
                ds41_lane_pcie_write(lane_host + 512ull, TT_BM_L1_X_ACT_ADDR, (TT_DS41_DIM / 16u) * 256u);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                noc_read_pcie_async(lane_host, TT_DS41_L1_ROOT_VEC_ADDR + 1536u, 64u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                ds41_lane_pcie_write(lane_host, TT_DS41_L1_ROOT_VEC_ADDR + 1024u, 64u);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            } else {
                noc_write_async(g_cfg.dram_coord[0], lane_rec + 64u, TT_DS41_L1_ROOT_VEC_ADDR + 1088u, T * 64u, ID_SYNC);
                noc_write_async(g_cfg.dram_coord[0], lane_rec + 512u, TT_BM_L1_X_ACT_ADDR, (TT_DS41_DIM / 16u) * 256u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                noc_write_async(g_cfg.dram_coord[0], lane_rec, TT_DS41_L1_ROOT_VEC_ADDR + 1024u, 64u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
        }
        ds41_prof(DS41_PD_M2);
        round_release(seq);
    } else {
        wait_round(seq);
    }
    const auto *pks = (const Ds41MoePicks *)TT_DS41_L1_VER_PICKS_ADDR;
    const uint32_t nu = ((const uint32_t *)TT_DS41_L1_VER_UNIQ_ADDR)[0];
    const uint32_t total_miss = ((const uint32_t *)TT_DS41_L1_VER_UNIQ_ADDR)[1];
    const auto *uarr = (const Ds41VerUniqRes *)(TT_DS41_L1_VER_UNIQ_ADDR + 16u);

    // M3: (nu unique resident experts + 1 shared expert) x 36 strip pairs dealt across 112 helpers.
    // Resident expert strip pair runs mvmul_strip_groups<false>(..., rows = T) directly against X_ACT (1 FPU pass for all T rows!).
    ++g_round;
    seq = g_round;
    if (helper) {
        const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
        const uint32_t k_tiles = TT_DS41_DIM / 16u, x_gstride = k_tiles * 256u;
        const uint32_t tot_tasks = (nu + 1u) * kHalf;
        bool bfp4_setup = false;
        for (uint32_t task = h; task < tot_tasks; task += nh) {
            const uint32_t u = task / kHalf, st = task % kHalf;
            if (u < nu) {
                if (!bfp4_setup) {
                    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                    mvmul_setup(TT_Q38_WFMT_BFP4, k_tiles, TT_BM_L1_X_ACT_ADDR, true, false);
                    bfp4_setup = true;
                }
                const Ds41VerUniqRes &ur = uarr[u];
                const uint32_t sx0 = st, sx1 = st + kHalf;
                noc_read_async(g_cfg.dram_coord[sx0 & 7u], m.gu_dram + (uint32_t(ur.slot) * 9u + (sx0 >> 3)) * m.gu_sb,
                               TT_DS41_L1_W_STAGE_ADDR, m.gu_sb, 0u);
                noc_read_async(g_cfg.dram_coord[sx1 & 7u], m.gu_dram + (uint32_t(ur.slot) * 9u + (sx1 >> 3)) * m.gu_sb,
                               TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE, m.gu_sb, 1u);
                noc_wait_id(NOC0_BASE, 0u);
                mvmul_strip_groups<false>(TT_DS41_L1_W_STAGE_ADDR, TT_BM_L1_X_ACT_ADDR, x_gstride, TT_DS41_L1_GEN_SCRATCH_ADDR,
                                          512u, k_tiles, TT_Q38_WFMT_BFP4, T);
                noc_wait_id(NOC0_BASE, 1u);
                mvmul_strip_groups<false>(TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE, TT_BM_L1_X_ACT_ADDR, x_gstride,
                                          TT_DS41_L1_GEN_SCRATCH_ADDR + 512u, 512u, k_tiles, TT_Q38_WFMT_BFP4, T);
                const float *gg = (const float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
                const float *uu = (const float *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 512u);
                uint16_t *hb = (uint16_t *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 1024u);
                for (uint32_t k = 0u; k < ur.cnt; ++k) {
                    const uint32_t tok = ur.tok[k], pk_i = ur.pick[k];
                    const float wt = pks[tok].wts[pk_i];
                    uint16_t *dst = hb + k * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        dst[l] = q38_f32_to_bf16(ds41_swiglu(gg[tok * 16u + l], uu[tok * 16u + l], m.lim) * wt);
                    }
                }
                FENCE_L1();
                for (uint32_t k = 0u; k < ur.cnt; ++k) {
                    const uint32_t tok = ur.tok[k], pk_i = ur.pick[k];
                    noc_write_async(g_cfg.root_noc0,
                                    kHAgBase + (c * T + tok) * 8192u + (pk_i * TT_DS41_INTER_CHIP + st * 16u) * 2u,
                                    TT_DS41_L1_GEN_SCRATCH_ADDR + 1024u + k * 32u, 32u, ID_SYNC);
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);
            } else {                                                      // shared expert: M1's shgu outputs on root SUB_BUF
                const uint32_t g_off = (kRtr + st) * (T * 64u), u_off = (kRtr + kHalf + st) * (T * 64u);
                noc_read_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + g_off, TT_DS41_L1_GEN_SCRATCH_ADDR, T * 64u, ID_SYNC);
                noc_read_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + u_off, TT_DS41_L1_GEN_SCRATCH_ADDR + 512u, T * 64u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                const float *gg = (const float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
                const float *uu = (const float *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 512u);
                uint16_t *hb = (uint16_t *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 1024u);
                for (uint32_t t = 0u; t < T; ++t) {
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        hb[t * 16u + l] = q38_f32_to_bf16(ds41_swiglu(gg[t * 16u + l], uu[t * 16u + l], m.lim_sh));
                    }
                }
                FENCE_L1();
                for (uint32_t t = 0u; t < T; ++t) {
                    noc_write_async(g_cfg.root_noc0,
                                    kHAgBase + (c * T + t) * 8192u + (TT_DS41_TOP_K * TT_DS41_INTER_CHIP + st * 16u) * 2u,
                                    TT_DS41_L1_GEN_SCRATCH_ADDR + 1024u + t * 32u, 32u, ID_SYNC);
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
        }
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(g_cfg.num_helpers, seq);
        round_release(seq);
    } else {
        wait_round(seq);
    }
    ds41_prof(DS41_PD_M3);

    // M4: all-gather h_ag ([4 chips][T][8192 B])
    ++g_round;
    seq = g_round;
    if (root) {
        bm_ring_ag_prime(kHAgBase, T * 8192u);
        bm_ag_and_mcast_root(kHAgBase, T * 8192u);
        round_release(seq);
    } else {
        wait_round(seq);
    }
    ds41_prof(DS41_PD_M4_AG);

    // M5: 80 helpers (strip s = 0..79) accumulate resident down (ascending expert id, rows = ur.cnt) then shared down (rows = T)
    const uint32_t kYStride = T * TT_DS41_DIM_CHIP * 4u;
    ++g_round;
    seq = g_round;
    if (helper && g_cfg.helper_idx < 80u) {
        const uint32_t s = g_cfg.helper_idx;
        constexpr uint32_t kKT = TT_DS41_MOE_INTER / 16u;                 // 144
        constexpr uint32_t kXStride = kKT * 256u;                         // 36,864 B
        float acc[TT_DS41_MAX_VER][16];
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t l = 0u; l < 16u; ++l) {
                acc[t][l] = 0.0f;
            }
        }
        uint16_t *xh = (uint16_t *)TT_DS41_L1_VER_XH_ADDR;
        if (nu > 0u) {
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(TT_Q38_WFMT_BFP4, kKT, TT_DS41_L1_VER_XH_ADDR, true, false);
            for (uint32_t u = 0u; u < nu; ++u) {
                const Ds41VerUniqRes &ur = uarr[u];
                noc_read_async(g_cfg.dram_coord[s & 7u], m.dn_dram + (uint32_t(ur.slot) * 10u + (s >> 3)) * m.dn_sb,
                               TT_DS41_L1_W_STAGE_ADDR, m.dn_sb, 0u);
                for (uint32_t k = 0u; k < ur.cnt; ++k) {
                    const uint32_t tok = ur.tok[k], pk_i = ur.pick[k];
                    for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                        const uint32_t *src =
                            (const uint32_t *)(kHAgBase + (cc * T + tok) * 8192u + pk_i * TT_DS41_INTER_CHIP * 2u);
                        for (uint32_t kt = 0u; kt < 36u; ++kt) {
                            uint32_t *dst = (uint32_t *)(xh + (((cc * 36u + kt) * 8u) + k) * 16u);
                            for (uint32_t w = 0u; w < 8u; ++w) {
                                dst[w] = src[kt * 8u + w];
                            }
                        }
                    }
                }
                FENCE_L1();
                noc_wait_id(NOC0_BASE, 0u);
                mvmul_strip_groups<false>(TT_DS41_L1_W_STAGE_ADDR, TT_DS41_L1_VER_XH_ADDR, kXStride, TT_DS41_L1_GEN_SCRATCH_ADDR,
                                          512u, kKT, TT_Q38_WFMT_BFP4, ur.cnt);
                const float *o = (const float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
                for (uint32_t k = 0u; k < ur.cnt; ++k) {
                    const uint32_t tok = ur.tok[k];
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        acc[tok][l] = acc[tok][l] + o[k * 16u + l];
                    }
                }
            }
        }
        // Shared expert down (BFP8 HiFi2, rows = T)
        noc_read_async(g_cfg.dram_coord[s & 7u], m.shdn_dram + (s >> 3) * m.shdn_sb, TT_DS41_L1_W_STAGE_ADDR, m.shdn_sb, 0u);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                const uint32_t *src =
                    (const uint32_t *)(kHAgBase + (cc * T + t) * 8192u + TT_DS41_TOP_K * TT_DS41_INTER_CHIP * 2u);
                for (uint32_t kt = 0u; kt < 36u; ++kt) {
                    uint32_t *dst = (uint32_t *)(xh + (((cc * 36u + kt) * 8u) + t) * 16u);
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        dst[w] = src[kt * 8u + w];
                    }
                }
            }
        }
        FENCE_L1();
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
        mvmul_setup(TT_Q38_WFMT_BFP8, kKT, TT_DS41_L1_VER_XH_ADDR, true, false);
        noc_wait_id(NOC0_BASE, 0u);
        mvmul_strip_groups<true>(TT_DS41_L1_W_STAGE_ADDR, TT_DS41_L1_VER_XH_ADDR, kXStride, TT_DS41_L1_GEN_SCRATCH_ADDR, 512u, kKT,
                                 TT_Q38_WFMT_BFP8, T);
        const float *so = (const float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
        float *out_s = (float *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 512u);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t l = 0u; l < 16u; ++l) {
                out_s[t * 16u + l] = acc[t][l] + so[t * 16u + l];
            }
        }
        FENCE_L1();
        for (uint32_t t = 0u; t < T; ++t) {
            noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + (c * T + t) * (TT_DS41_DIM_CHIP * 4u) + s * 64u,
                            TT_DS41_L1_GEN_SCRATCH_ADDR + 512u + t * 64u, 64u, ID_SYNC);
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        round_contribute(0u, 0u, 0u, s, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(80u, seq);
        ds41_prof(DS41_PD_M5);
        if ((lane_host != 0ull || lane_rec != 0u) && total_miss != 0u) {
            volatile uint32_t *lseq = (volatile uint32_t *)TT_DS41_L1_LANE_SEQ_ADDR;
            while (*lseq != lane_tag) {
            }
            for (uint32_t t = 0u; t < T; ++t) {
                noc_read_async(g_cfg.dram_coord[0], v.lane_out_dram + t * (TT_DS41_DIM_CHIP * 4u), TT_DS41_L1_LANE_P3_ADDR,
                               TT_DS41_DIM_CHIP * 4u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                float *dst = (float *)(TT_BM_L1_SUB_BUF_ADDR + (c * T + t) * (TT_DS41_DIM_CHIP * 4u));
                const float *lp = (const float *)TT_DS41_L1_LANE_P3_ADDR;
                for (uint32_t i = 0u; i < TT_DS41_DIM_CHIP; ++i) {
                    dst[i] = dst[i] + lp[i];
                }
            }
        }
        ds41_prof(DS41_PD_M5_LANE);
        bm_ring_ag_prime(TT_BM_L1_SUB_BUF_ADDR, kYStride);
        bm_ag_and_mcast_root(TT_BM_L1_SUB_BUF_ADDR, kYStride);
        ds41_prof(DS41_PD_M5_AG);
        round_release(seq);
    } else {
        wait_round(seq);
    }
}

// Multi-row final collapse + 1-pass LM head (rows = T <= 6) + per-token argmax -> st.top1_tok[0..T-1], optional logits_dram.
[[gnu::noinline]] static void ds41_ver_head(const Ds41TailDesc &td, const Ds41VerifyDesc &v, volatile BmStatus &st, bool bf16_logits) {
    const bool helper = !g_cfg.is_lead;
    const bool owner = ds41_mhc_is_owner();
    const bool root = g_cfg.core_idx == 0u;
    const uint32_t o = g_cfg.helper_idx, c = g_cfg.chip_idx, T = v.T;
    const bool save_lg = (v.ver_flags & TT_DS41_VER_SAVE_LOGITS) != 0u;
    if (owner) {
        noc_read_async(g_cfg.dram_coord[0], td.onorm_dram + o * (TT_DS41_MHC_DIMS * 4u), TT_DS41_L1_MHC_W_ADDR,
                       TT_DS41_MHC_DIMS * 4u, ID_PREFETCH);
    }
    ++g_round;
    uint32_t seq = g_round;
    if (owner) {
        noc_wait_id(NOC0_BASE, ID_PREFETCH);
        const float *h_all = (const float *)TT_DS41_L1_VER_H_ADDR;
        const float *pre_all = (const float *)TT_DS41_L1_VER_PRE_ADDR;
        float *x_all = (float *)TT_DS41_L1_VER_X_ADDR;
        float *part_all = (float *)TT_DS41_L1_VER_PART_ADDR;
        for (uint32_t t = 0u; t < T; ++t) {
            ds41_collapse_owner(h_all + t * 256u, pre_all + t * TT_DS41_HC, x_all + t * TT_DS41_MHC_DIMS, part_all + t * 32u);
        }
        FENCE_L1();
        for (uint32_t t = 0u; t < T; ++t) {
            noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + t * (TT_DS41_MHC_OWNERS * 128u) + o * 128u,
                            TT_DS41_L1_VER_PART_ADDR + t * 128u, 128u, ID_SYNC);
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        round_contribute(0u, 0u, 0u, o, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(TT_DS41_MHC_OWNERS, seq);
        auto *ps = (Ds41MhcParams *)TT_DS41_L1_VER_MHC_PSRC_ADDR;
        for (uint32_t t = 0u; t < T; ++t) {
            ps[t].r_x = ds41_collapse_scale((const float *)(TT_BM_L1_SUB_BUF_ADDR + t * (TT_DS41_MHC_OWNERS * 128u)),
                                            TT_DS41_MHC_OWNERS, td.eps);
        }
        mcast_all_src_dst(TT_DS41_L1_VER_MHC_PSRC_ADDR, TT_DS41_L1_VER_MHC_PARAMS_ADDR, T * 128u);
        round_release(seq);
    } else {
        wait_round(seq);
    }
    ++g_round;
    seq = g_round;
    if (owner) {
        const auto *ps = (const Ds41MhcParams *)TT_DS41_L1_VER_MHC_PARAMS_ADDR;
        const float *x_all = (const float *)TT_DS41_L1_VER_X_ADDR;
        const float *w = (const float *)TT_DS41_L1_MHC_W_ADDR;
        uint16_t *xn = (uint16_t *)TT_DS41_L1_VER_XN_ADDR;
        for (uint32_t i = 0u; i < 256u; ++i) {
            ((uint32_t *)xn)[i] = 0u;
        }
        uint16_t row64[TT_DS41_MHC_DIMS];
        for (uint32_t t = 0u; t < T; ++t) {
            ds41_mhc_owner_norm(x_all + t * TT_DS41_MHC_DIMS, ps[t].r_x, w, row64);
            for (uint32_t k4 = 0u; k4 < 4u; ++k4) {
                uint16_t *dst = xn + (k4 * 8u + t) * 16u;
                for (uint32_t d = 0u; d < 16u; ++d) {
                    dst[d] = row64[k4 * 16u + d];
                }
            }
        }
        FENCE_L1();
        round_contribute(TT_DS41_L1_VER_XN_ADDR, TT_BM_L1_X_ACT_ADDR + o * 1024u, 1024u, o, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(TT_DS41_MHC_OWNERS, seq);
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, (TT_DS41_DIM / 16u) * 256u);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 1-pass LM head across 112 helpers (2,020 strips, K = 5120, BFP8 HiFi2, rows = T)
    ++g_round;
    seq = g_round;
    if (helper) {
        const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
        const uint32_t count = (TT_DS41_HEAD_STRIPS > h) ? ((TT_DS41_HEAD_STRIPS - 1u - h) / nh + 1u) : 0u;
        float bv[TT_DS41_MAX_VER];
        uint32_t bi[TT_DS41_MAX_VER];
        for (uint32_t t = 0u; t < T; ++t) {
            bv[t] = -1e30f;
            bi[t] = 0xFFFFFFFFu;
        }
        if (count > 0u) {
            constexpr uint32_t kKT = TT_DS41_DIM / 16u, kXStride = kKT * 256u;
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(TT_Q38_WFMT_BFP8, kKT, TT_BM_L1_X_ACT_ADDR, true, false);
            for (uint32_t i = 0u; i < 2u && i < count; ++i) {
                const uint32_t s = h + i * nh;
                noc_read_async(g_cfg.dram_coord[s & 7u], td.head_dram + (s >> 3) * td.head_sb,
                               TT_DS41_L1_W_STAGE_ADDR + (i & 1u) * TT_DS41_W_SLOT_STRIDE, td.head_sb, i & 1u);
            }
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t s = h + i * nh, slot = i & 1u;
                noc_wait_id(NOC0_BASE, slot);
                const uint32_t stage = TT_DS41_L1_W_STAGE_ADDR + slot * TT_DS41_W_SLOT_STRIDE;
                const uint32_t out_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + (i & 3u) * 512u;
                uint32_t nc = 0u, na = 0u, nb = 0u;
                if (i + 2u < count) {
                    const uint32_t ns = h + (i + 2u) * nh;
                    nc = g_cfg.dram_coord[ns & 7u];
                    na = td.head_dram + (ns >> 3) * td.head_sb;
                    nb = td.head_sb;
                }
                mvmul_strip_groups<true>(stage, TT_BM_L1_X_ACT_ADDR, kXStride, out_l1, 512u, kKT, TT_Q38_WFMT_BFP8, T, nc, na, nb,
                                         slot);
                const float *ov = (const float *)out_l1;
                for (uint32_t t = 0u; t < T; ++t) {
                    const float *row = ov + t * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        const uint32_t idx = s * 16u + l;
                        const float val = row[l];
                        if (val > bv[t] || (val == bv[t] && idx < bi[t])) {
                            bv[t] = val;
                            bi[t] = idx;
                        }
                    }
                    if (save_lg) {
                        if (bf16_logits) {
                            uint16_t *b16 = (uint16_t *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 2048u + t * 32u);
                            for (uint32_t l = 0u; l < 16u; ++l) {
                                b16[l] = q38_f32_to_bf16(row[l]);
                            }
                            FENCE_L1();
                            noc_write_async(g_cfg.dram_coord[0], v.logits_dram + t * (TT_DS41_VOCAB_CHIP * 2u) + s * 32u,
                                            TT_DS41_L1_GEN_SCRATCH_ADDR + 2048u + t * 32u, 32u, ID_SYNC);
                        } else {
                            noc_write_async(g_cfg.dram_coord[0], v.logits_dram + t * (TT_DS41_VOCAB_CHIP * 4u) + s * 64u,
                                            out_l1 + t * 64u, 64u, ID_SYNC);
                        }
                    }
                }
                if (save_lg) {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                }
            }
        }
        uint32_t *res = (uint32_t *)TT_DS41_L1_GEN_SCRATCH_ADDR;
        for (uint32_t t = 0u; t < T; ++t) {
            res[2u * t] = q38_f32_to_u32(bv[t]);
            res[2u * t + 1u] = c * TT_DS41_VOCAB_CHIP + bi[t];
        }
        FENCE_L1();
        round_contribute(TT_DS41_L1_GEN_SCRATCH_ADDR, TT_BM_L1_SUB_BUF_ADDR + h * 64u, 64u, h, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(g_cfg.num_helpers, seq);
        uint32_t *mine = (uint32_t *)(TT_DS41_L1_HEAD_AG_ADDR + c * 64u);
        for (uint32_t t = 0u; t < T; ++t) {
            float bv = -1e30f;
            uint32_t bi = 0xFFFFFFFFu;
            for (uint32_t h = 0u; h < g_cfg.num_helpers; ++h) {
                const uint32_t *r = (const uint32_t *)(TT_BM_L1_SUB_BUF_ADDR + h * 64u);
                const float val = q38_u32_to_f32(r[2u * t]);
                const uint32_t idx = r[2u * t + 1u];
                if (val > bv || (val == bv && idx < bi)) {
                    bv = val;
                    bi = idx;
                }
            }
            mine[2u * t] = q38_f32_to_u32(bv);
            mine[2u * t + 1u] = bi;
        }
        bm_ring_ag_prime(TT_DS41_L1_HEAD_AG_ADDR, 64u);
        bm_ag_and_mcast_root(TT_DS41_L1_HEAD_AG_ADDR, 64u);
        for (uint32_t t = 0u; t < T; ++t) {
            float best = -1e30f;
            uint32_t tok = 0u;
            for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                const uint32_t *pr = (const uint32_t *)(TT_DS41_L1_HEAD_AG_ADDR + cc * 64u);
                const float pv = q38_u32_to_f32(pr[2u * t]);
                const uint32_t pi = pr[2u * t + 1u];
                if (cc == 0u || pv > best) {
                    best = pv;
                    tok = pi;
                }
            }
            st.top1_tok[t] = int32_t(tok);
            st.top1_logit[t] = best;
        }
        round_release(seq);
    } else {
        wait_round(seq);
    }
}

// TT_DS41_OP_FORWARD_VERIFY: T = 1 .. TT_DS41_MAX_VER tokens through the trunk model (arg0 gdesc, arg1 vdesc, arg2 flags).
[[gnu::noinline]] static void ds41_forward_verify(const BmCmd &cmd, volatile BmStatus &st) {
    const bool root = g_cfg.core_idx == 0u;
    const bool owner = ds41_mhc_is_owner();
    const uint32_t o = g_cfg.helper_idx;
    ++g_round;
    if (root) {
        noc_read_async(g_cfg.dram_coord[0], cmd.arg0, TT_BM_L1_LAYERS_ADDR, TT_DS41_FWD_DESC_BYTES, ID_SYNC);
        noc_read_async(g_cfg.dram_coord[0], cmd.arg1, TT_DS41_L1_VER_VDESC_ADDR, sizeof(Ds41VerifyDesc), ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        auto *gw = (uint32_t *)TT_BM_L1_LAYERS_ADDR;
        gw[2] = cmd.arg2;
        const Ds41VerifyDesc &v0 = ds41_vdesc();
        noc_read_async(g_cfg.dram_coord[0], v0.rope_dram, TT_DS41_L1_VER_ROPE_ADDR, v0.T * 768u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        mcast_all_src_dst(TT_BM_L1_LAYERS_ADDR, TT_BM_L1_LAYERS_ADDR, TT_DS41_FWD_DESC_BYTES);
        mcast_all_src_dst(TT_DS41_L1_VER_VDESC_ADDR, TT_DS41_L1_VER_VDESC_ADDR, sizeof(Ds41VerifyDesc));
        mcast_all_src_dst(TT_DS41_L1_VER_ROPE_ADDR, TT_DS41_L1_VER_ROPE_ADDR, v0.T * 768u);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    const Ds41GlobalDesc &g = ds41_gdesc();
    const Ds41VerifyDesc &v = ds41_vdesc();
    const uint32_t T = v.T;
    const uint32_t n_layers = v.n_layers ? v.n_layers : g.n_layers;
    const uint32_t t0 = wall_clock_lo();

    // Load T embeddings into owner h[0..T-1][4][64] and set pre[t] = [1, 0, 0, 0]
    if (owner) {
        float *h_all = (float *)TT_DS41_L1_VER_H_ADDR;
        float *pre_all = (float *)TT_DS41_L1_VER_PRE_ADDR;
        for (uint32_t t = 0u; t < T; ++t) {
            float *ht = h_all + t * (TT_DS41_HC * TT_DS41_MHC_DIMS);
            noc_read_async(g_cfg.dram_coord[0], v.embed_dram + (t * TT_DS41_DIM + o * TT_DS41_MHC_DIMS) * 4u,
                           uint32_t(uintptr_t(ht)), 256u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t j = 1u; j < TT_DS41_HC; ++j) {
                for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
                    ht[j * TT_DS41_MHC_DIMS + d] = ht[d];
                }
            }
            pre_all[t * TT_DS41_HC + 0u] = 1.0f;
            pre_all[t * TT_DS41_HC + 1u] = pre_all[t * TT_DS41_HC + 2u] = pre_all[t * TT_DS41_HC + 3u] = 0.0f;
        }
    }
    ds41_prof(DS41_PD_START);

    for (uint32_t l = 0u; l < n_layers; ++l) {
        const Ds41LayerDesc &ld = ds41_ldesc(l);
        ds41_prof_row(l);
        for (uint32_t k = 0u; k < 2u; ++k) {
            if (l == g.engram_layer[k]) {
                ds41_root_load_mcast(g.engram_misc_dram[k], TT_DS41_L1_ATT_MISC_ADDR, 64u);
                const Ds41TailDesc ed = *(const Ds41TailDesc *)TT_DS41_L1_ATT_MISC_ADDR;
                ds41_ver_engram(ed, v, k);
                ds41_prof(DS41_PD_ENGRAM);
            }
        }
        // DSpark taps: streams' mean entering layers 37, 38, 39
        if ((v.ver_flags & TT_DS41_VER_TAPS) != 0u && l >= 37u && l <= 39u) {
            ds41_ver_capture_tap(v, l - 37u);
        }
        // Attention
        if (owner) {
            ds41_mhc_owner_load(ld.fn_attn_dram, ld.attn_norm_dram);
        }
        ds41_ver_mhc_pre(T, g.hc_iters, ld.mhc_attn_dram, g.eps, g.hc_eps);
        ds41_prof(DS41_PD_MHC_A);
        ++g_round;
        if (root) {
            noc_read_async(g_cfg.dram_coord[0], ld.attn_misc_dram, TT_DS41_L1_ATT_MISC_ADDR, 16384u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            auto *mw = (uint32_t *)TT_DS41_L1_ATT_MISC_ADDR;
            if (!ds41_ver_multi(v)) {
                ds41_patch_slot_kv(*(Ds41AttnDesc *)TT_DS41_L1_ATT_MISC_ADDR, g, v.base_slot);
            }
            mw[TT_DS41_ATT_MISC_EPS] = q38_f32_to_u32(g.eps);
            mcast_all_src_dst(TT_DS41_L1_ATT_MISC_ADDR, TT_DS41_L1_ATT_MISC_ADDR, 16384u);
            round_release(g_round);
        } else {
            wait_round(g_round);
        }
        ds41_prof(DS41_PD_ATT_MISC);
        {
            const Ds41AttnDesc ad = *(const Ds41AttnDesc *)TT_DS41_L1_ATT_MISC_ADDR;
            ds41_ver_attn_layer(ad, v, l);
        }
        if (owner) {
            ds41_ver_mhc_post_owner(T, TT_BM_L1_SUB_BUF_ADDR);
        }
        // MoE
        if (owner) {
            ds41_mhc_owner_load(ld.fn_ffn_dram, ld.ffn_norm_dram);
        }
        ds41_ver_mhc_pre(T, g.hc_iters, ld.mhc_ffn_dram, g.eps, g.hc_eps);
        ds41_prof(DS41_PD_MHC_F);
        ds41_root_load_mcast(ld.moe_misc_dram, TT_DS41_L1_ATT_MISC_ADDR, 4096u);
        ds41_prof(DS41_PD_MOE_MISC);
        {
            const Ds41MoeDesc md = *(const Ds41MoeDesc *)TT_DS41_L1_ATT_MISC_ADDR;
            const bool lane = (g.flags & TT_DS41_FWD_LANE) != 0u;
            const uint64_t lane_host = lane ? ((uint64_t(g.lane_rec_host_hi) << 32) | g.lane_rec_host_lo) : 0ull;
            ds41_ver_moe_layer(md, (const float *)TT_DS41_L1_ATT_MISC_ADDR + TT_DS41_MOE_MISC_BIAS, v,
                               lane ? g.lane_rec_dram : 0u, ((cmd.seq & 0x01FFFFFFu) << 6) | l, l, lane_host);
        }
        if (owner) {
            ds41_ver_mhc_post_owner(T, TT_BM_L1_SUB_BUF_ADDR);
        }
    }

    ds41_prof_row(TT_DS41_PROF_OUTSIDE);
    if (g.flags & TT_DS41_FWD_HEAD) {
        ds41_root_load_mcast(g.tail_misc_dram, TT_DS41_L1_ATT_MISC_ADDR, 64u);
        const Ds41TailDesc td = *(const Ds41TailDesc *)TT_DS41_L1_ATT_MISC_ADDR;
        ds41_ver_head(td, v, st, (g.flags & TT_DS41_FWD_LOGITS_BF16) != 0u);
    }
    ds41_prof(DS41_PD_HEAD);
    if (root) {
        st.total_cycles = wall_clock_lo() - t0;
    }
}

// TT_DS41_OP_ROLLBACK: restore ring slots [keep .. T-1] and ratio-2 state_dram from cmp_snap[keep - 1] across all layers in parallel.
// arg0 = gdesc DRAM, arg1 = vdesc DRAM, arg2 = keep (1 <= keep < T).
[[gnu::noinline]] static void ds41_rollback(const BmCmd &cmd, volatile BmStatus &st) {
    const bool root = g_cfg.core_idx == 0u;
    const bool helper = !g_cfg.is_lead;
    const uint32_t keep = cmd.arg2;
    ++g_round;
    if (root) {
        noc_read_async(g_cfg.dram_coord[0], cmd.arg0, TT_BM_L1_LAYERS_ADDR, TT_DS41_FWD_DESC_BYTES, ID_SYNC);
        noc_read_async(g_cfg.dram_coord[0], cmd.arg1, TT_DS41_L1_VER_VDESC_ADDR, sizeof(Ds41VerifyDesc), ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        mcast_all_src_dst(TT_BM_L1_LAYERS_ADDR, TT_BM_L1_LAYERS_ADDR, TT_DS41_FWD_DESC_BYTES);
        mcast_all_src_dst(TT_DS41_L1_VER_VDESC_ADDR, TT_DS41_L1_VER_VDESC_ADDR, sizeof(Ds41VerifyDesc));
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    const Ds41GlobalDesc &g = ds41_gdesc();
    const Ds41VerifyDesc &v = ds41_vdesc();
    const uint32_t n_layers = v.n_layers ? v.n_layers : g.n_layers;
    const uint32_t t0 = wall_clock_lo();
    ++g_round;
    const uint32_t seq = g_round;
    if (helper && g_cfg.helper_idx < n_layers) {
        const uint32_t l = g_cfg.helper_idx;
        const Ds41LayerDesc &ld = ds41_ldesc(l);
        noc_read_async(g_cfg.dram_coord[0], ld.attn_misc_dram, TT_DS41_L1_GEN_SCRATCH_ADDR, sizeof(Ds41AttnDesc), ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        Ds41AttnDesc ad = *(const Ds41AttnDesc *)TT_DS41_L1_GEN_SCRATCH_ADDR;
        ds41_patch_slot_kv(ad, g, v.base_slot);
        // Restore ring slots in reverse order (T-1 down to keep) in case any wrap occurred (never for T<=6 < 128, still safe)
        const uint32_t ring_bak_layer = v.ring_bak_dram + l * (TT_DS41_MAX_VER * 1024u);
        for (uint32_t t = v.T; t-- > keep;) {
            const uint32_t slot = (v.p0 + t) % TT_DS41_WINDOW;
            noc_read_async(g_cfg.dram_coord[0], ring_bak_layer + t * 1024u, TT_DS41_L1_W_STAGE_ADDR, 1024u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            noc_write_async(g_cfg.dram_coord[slot & 7u], ad.ring_dram + (slot >> 3) * 1024u, TT_DS41_L1_W_STAGE_ADDR, 1024u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        // Restore ratio-2 compressor state from snapshot after token (keep - 1)
        if ((ad.flags & TT_DS41_ATT_KV_SOURCE) != 0u && ad.ratio == 2u && keep > 0u) {
            const uint32_t cmp_snap_layer = v.cmp_snap_dram + l * (TT_DS41_MAX_VER * TT_DS41_CMP_STATE_BYTES);
            noc_read_async(g_cfg.dram_coord[0], cmp_snap_layer + (keep - 1u) * TT_DS41_CMP_STATE_BYTES, TT_DS41_L1_W_STAGE_ADDR,
                           TT_DS41_CMP_STATE_BYTES, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            noc_write_async(g_cfg.dram_coord[0], ad.state_dram, TT_DS41_L1_W_STAGE_ADDR, TT_DS41_CMP_STATE_BYTES, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        round_contribute(0u, 0u, 0u, l, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(n_layers, seq);
        st.total_cycles = wall_clock_lo() - t0;
        round_release(seq);
    } else {
        wait_round(seq);
    }
}
