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

// Multi-row (T <= 6) strip-segment matvec (strip-major output: [total_strips][T][16] F32 at root `out`), double-buffered.
static void ds41_ver_mv_segs(const Ds41MvSeg *seg, uint32_t n_seg, uint32_t out, uint32_t T) {
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    uint32_t total = 0u;
    for (uint32_t g = 0u; g < n_seg; ++g) {
        total += seg[g].n;
    }
    const uint32_t count = (total > h) ? ((total - 1u - h) / nh + 1u) : 0u;
    if (count == 0u) {
        return;
    }
    auto find_seg = [&](uint32_t j, uint32_t &s_out) -> const Ds41MvSeg & {
        uint32_t g = 0u, s = j;
        while (s >= seg[g].n) {
            s -= seg[g].n;
            ++g;
        }
        s_out = s;
        return seg[g];
    };
    for (uint32_t i = 0u; i < 2u && i < count; ++i) {
        uint32_t s = 0u;
        const Ds41MvSeg &sg = find_seg(h + i * nh, s);
        noc_read_async(g_cfg.dram_coord[s & 7u], sg.dram + (s >> 3) * sg.sb,
                       TT_DS41_L1_W_STAGE_ADDR + (i & 1u) * TT_DS41_W_SLOT_STRIDE, sg.sb, i & 1u);
    }
    uint32_t wr_infl = 0u;
    uint32_t cur_fmt = 0xFFFFFFFFu, cur_x = 0xFFFFFFFFu, cur_k = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        uint32_t s = 0u;
        const Ds41MvSeg &sg = find_seg(h + i * nh, s);
        const uint32_t slot = i & 1u;
        const uint32_t k_tiles = sg.k / 16u;
        if (sg.wfmt != cur_fmt || sg.x != cur_x || sg.k != cur_k) {
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(sg.wfmt, k_tiles, sg.x, true, false);
            cur_fmt = sg.wfmt;
            cur_x = sg.x;
            cur_k = sg.k;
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
            uint32_t ns = 0u;
            const Ds41MvSeg &nsg = find_seg(h + (i + 2u) * nh, ns);
            nc = g_cfg.dram_coord[ns & 7u];
            na = nsg.dram + (ns >> 3) * nsg.sb;
            nb = nsg.sb;
        }
        if (sg.wfmt == TT_Q38_WFMT_BFP4) {
            mvmul_strip_groups<false>(stage, sg.x, k_tiles * 256u, out_l1, 512u, k_tiles, sg.wfmt, T, nc, na, nb, slot);
        } else {
            mvmul_strip_groups<true>(stage, sg.x, k_tiles * 256u, out_l1, 512u, k_tiles, sg.wfmt, T, nc, na, nb, slot);
        }
        noc_write_async(g_cfg.root_noc0, out + (sg.base + s) * (T * 64u), out_l1, T * 64u, ID_SYNC);
        ++wr_infl;
    }
    noc_wait_id(NOC0_BASE, ID_SYNC);
}

// Phase S1-1: Batched wq_b (512 strips, K = 1280, BFP8 HiFi2, rows = T) with fused RoPE + BF16 directly into
// helpers 0..31 private L1 TT_DS41_L1_VER_Q_BUF_ADDR ([T][16 heads][16 BF16]), eliminating v.q_scr_dram DRAM traffic!
[[gnu::noinline, gnu::optimize("Os")]] static void ds41_ver_wqb_to_qbuf(uint32_t wqb_dram, uint32_t wqb_sb, uint32_t T,
                                                   uint32_t rope_base, uint32_t rope_stride) {
    constexpr uint32_t kQb = TT_DS41_HEADS_CHIP * TT_DS41_HEAD_DIM / 16u;  // 512
    constexpr uint32_t kKT = TT_DS41_Q_LORA / 16u;                         // 80
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t count = (kQb > h) ? ((kQb - 1u - h) / nh + 1u) : 0u;
    if (count == 0u) {
        return;
    }
    for (uint32_t i = 0u; i < 2u && i < count; ++i) {
        const uint32_t s = h + i * nh;
        noc_read_async(g_cfg.dram_coord[s & 7u], wqb_dram + (s >> 3) * wqb_sb,
                       TT_DS41_L1_W_STAGE_ADDR + (i & 1u) * TT_DS41_W_SLOT_STRIDE, wqb_sb, i & 1u);
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
    mvmul_setup(TT_Q38_WFMT_BFP8, kKT, TT_BM_L1_X_ACT_ADDR, true, false);
    uint32_t wr_infl = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t s = h + i * nh;
        const uint32_t slot = i & 1u;
        noc_wait_id(NOC0_BASE, slot);
        const uint32_t stage = TT_DS41_L1_W_STAGE_ADDR + slot * TT_DS41_W_SLOT_STRIDE;
        const uint32_t out_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + (i & 3u) * 512u;
        const uint32_t qb_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + 4096u + (i & 3u) * 256u;
        if (wr_infl == 4u) {
            noc_wait_id(NOC0_BASE, ID_SYNC);
            wr_infl = 0u;
        }
        uint32_t nc = 0u, na = 0u, nb = 0u;
        if (i + 2u < count) {
            const uint32_t ns = h + (i + 2u) * nh;
            nc = g_cfg.dram_coord[ns & 7u];
            na = wqb_dram + (ns >> 3) * wqb_sb;
            nb = wqb_sb;
        }
        mvmul_strip_groups<true>(stage, TT_BM_L1_X_ACT_ADDR, kKT * 256u, out_l1, 512u, kKT, TT_Q38_WFMT_BFP8, T, nc, na, nb, slot);
        const uint32_t head = s >> 5, hh = s & 31u;
        const float *qraw = (const float *)out_l1;
        uint16_t *qb = (uint16_t *)qb_l1;
        for (uint32_t t = 0u; t < T; ++t) {
            const float *sr = qraw + t * 16u;
            uint16_t *dr = qb + t * 16u;
            if (hh >= 28u) {
                const float *cst = (const float *)(rope_base + t * rope_stride) + (hh - 28u) * 16u;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const float a0 = sr[2u * j], b0 = sr[2u * j + 1u];
                    const float cc = cst[2u * j], ss = cst[2u * j + 1u];
                    dr[2u * j] = q38_f32_to_bf16(a0 * cc - b0 * ss);
                    dr[2u * j + 1u] = q38_f32_to_bf16(a0 * ss + b0 * cc);
                }
            } else {
                for (uint32_t j = 0u; j < 16u; ++j) {
                    dr[j] = q38_f32_to_bf16(sr[j]);
                }
            }
        }
        FENCE_L1();
        if (hh == h) {
            for (uint32_t t = 0u; t < T; ++t) {
                const uint32_t *sp = (const uint32_t *)(qb_l1 + t * 32u);
                uint32_t *dp = (uint32_t *)(TT_DS41_L1_VER_Q_BUF_ADDR + (t * 16u + head) * 32u);
                for (uint32_t w = 0u; w < 8u; ++w) {
                    dp[w] = sp[w];
                }
            }
        } else {
            const uint32_t dst_c = g_cfg.helper_coords[hh];
            for (uint32_t t = 0u; t < T; ++t) {
                noc_write_async(dst_c, TT_DS41_L1_VER_Q_BUF_ADDR + (t * 16u + head) * 32u, qb_l1 + t * 32u, 32u, ID_SYNC);
            }
            ++wr_infl;
        }
    }
    noc_wait_id(NOC0_BASE, ID_SYNC);
}

// Phase S3-B: 32-lane Tensix SFPU mHC pre (eliminates ~5,500 RV32IM soft-float ops/owner!) + 1 hc_fn FPU pass + T-parallel Sinkhorn!
[[gnu::noinline]] static void ds41_ver_mhc_pre(uint32_t T, uint32_t iters, uint32_t mhc_dram, float eps, float hc_eps) {
    const bool owner = ds41_mhc_is_owner();
    const bool helper = !g_cfg.is_lead;
    const uint32_t o = g_cfg.helper_idx;
    if (owner && o < T) {
        noc_read_async(g_cfg.dram_coord[0], mhc_dram, TT_DS41_L1_W_STAGE_ADDR + 0x4000u, 128u, ID_PREFETCH);
    }
    ++g_round;
    const uint32_t seq1 = g_round;
    if (owner) {
        constexpr uint32_t kK = TT_DS41_HC * TT_DS41_MHC_DIMS;            // 256
        constexpr uint32_t kKT = kK / 16u;                                // 16
        constexpr uint32_t kHx = TT_DS41_L1_GEN_SCRATCH_ADDR + 0x1000u;   // 4 KB: [16 kt][8][16] BF16
        constexpr uint32_t kRed = TT_DS41_L1_GEN_SCRATCH_ADDR + 0x2000u;  // 256 B scalar reduction scratch
        const float *h_all = (const float *)TT_DS41_L1_VER_H_ADDR;
        const float *pre_all = (const float *)TT_DS41_L1_VER_PRE_ADDR;
        float *part_all = (float *)TT_DS41_L1_VER_PART_ADDR;
        uint16_t *hx = (uint16_t *)kHx;
        for (uint32_t kt = 0u; kt < kKT; ++kt) {
            for (uint32_t r = T; r < 8u; ++r) {
                uint32_t *zr = (uint32_t *)(hx + (kt * 8u + r) * 16u);
                zr[0] = 0u; zr[1] = 0u; zr[2] = 0u; zr[3] = 0u;
                zr[4] = 0u; zr[5] = 0u; zr[6] = 0u; zr[7] = 0u;
            }
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
        sfpu_setup_f32(false);
        for (uint32_t t = 0u; t < T; ++t) {
            const uint32_t ht_addr = TT_DS41_L1_VER_H_ADDR + t * 1024u;
            const uint32_t xt_addr = TT_DS41_L1_VER_X_ADDR + t * 256u;
            const float *pre = pre_all + t * TT_DS41_HC;
            float *pt = part_all + t * 32u;
            sfpu_unpack_f32_pipelined(ht_addr, 4u, 0u, false);
            TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
            for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 0u + eo));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 4u + eo));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 8u + eo));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 12u + eo));
                // x = pre[0]*h0 + pre[1]*h1 + pre[2]*h2 + pre[3]*h3
                sfpu_load_f32_imm<4u>(pre[0]); TTI_SFPMUL(4u, 0u, 9u, 5u, 0u);
                sfpu_load_f32_imm<4u>(pre[1]); TTI_SFPMAD(4u, 1u, 5u, 5u, 0u);
                sfpu_load_f32_imm<4u>(pre[2]); TTI_SFPMAD(4u, 2u, 5u, 5u, 0u);
                sfpu_load_f32_imm<4u>(pre[3]); TTI_SFPMAD(4u, 3u, 5u, 5u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(5u, 3u, 0u, 16u + eo));
                TTI_SFPMUL(5u, 5u, 9u, 4u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(4u, 3u, 0u, 20u + eo)); // x^2
                // h^2 sum across all 4 streams -> L6 (eo==0) / L7 (eo==2)
                if (eo == 0u) {
                    TTI_SFPMUL(0u, 0u, 9u, 6u, 0u);
                    TTI_SFPMAD(1u, 1u, 6u, 6u, 0u);
                    TTI_SFPMAD(2u, 2u, 6u, 6u, 0u);
                    TTI_SFPMAD(3u, 3u, 6u, 6u, 0u);
                } else {
                    TTI_SFPMUL(0u, 0u, 9u, 7u, 0u);
                    TTI_SFPMAD(1u, 1u, 7u, 7u, 0u);
                    TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
                    TTI_SFPMAD(3u, 3u, 7u, 7u, 0u);
                }
            }
            sfpu_pack_blocks_async(16u, 1u, xt_addr);
            wait_tensix(WAIT_PACK);
            pt[0] = sfpu_reduce_l67_scalar(kRed, 24u);
            TTI_SFPLOAD(6u, 3u, 0u, 20u);
            TTI_SFPLOAD(7u, 3u, 0u, 22u);
            pt[1u + TT_DS41_HC_MIX] = sfpu_reduce_l67_scalar(kRed, 24u);
            // Pure integer F32->BF16 transpose into kHx (zero soft-float!)
            const float *ht = h_all + t * kK;
            for (uint32_t kt = 0u; kt < kKT; ++kt) {
                const float *hs = ht + kt * 16u;
                uint16_t *dst = hx + (kt * 8u + t) * 16u;
                for (uint32_t d = 0u; d < 16u; ++d) {
                    dst[d] = q38_f32_to_bf16(hs[d]);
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
            if (t == o) {
                const uint32_t *sp = (const uint32_t *)(TT_DS41_L1_VER_PART_ADDR + t * 128u);
                uint32_t *dp = (uint32_t *)(TT_DS41_L1_VER_MHC_RX_ADDR + o * 128u);
                for (uint32_t w = 0u; w < 26u; ++w) {
                    dp[w] = sp[w];
                }
            } else {
                noc_write_async(g_cfg.helper_coords[t], TT_DS41_L1_VER_MHC_RX_ADDR + o * 128u,
                                TT_DS41_L1_VER_PART_ADDR + t * 128u, 128u, ID_SYNC);
            }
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
    // Parallel Sinkhorn across T helpers (h = 0 .. T-1) — partials & mhc_dram already in local L1!
    ++g_round;
    const uint32_t seq1b = g_round;
    if (helper && o < T) {
        const float *misc = (const float *)(TT_DS41_L1_W_STAGE_ADDR + 0x4000u);
        auto &out_p = *(Ds41MhcParams *)(TT_DS41_L1_W_STAGE_ADDR + 0x4100u);
        ds41_mhc_root((const float *)TT_DS41_L1_VER_MHC_RX_ADDR, TT_DS41_MHC_OWNERS, misc + TT_DS41_HC_MIX, misc, eps, hc_eps,
                      iters, out_p);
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
        uint16_t *xn = (uint16_t *)TT_DS41_L1_VER_XN_ADDR;                // [4 kt][8][16] BF16 = 1,024 B
        constexpr uint32_t kXnFlat = TT_DS41_L1_GEN_SCRATCH_ADDR;         // [T][64] BF16 = <= 1,024 B
        for (uint32_t k4 = 0u; k4 < 4u; ++k4) {
            for (uint32_t r = T; r < 8u; ++r) {
                uint32_t *zr = (uint32_t *)(xn + (k4 * 8u + r) * 16u);
                zr[0] = 0u; zr[1] = 0u; zr[2] = 0u; zr[3] = 0u;
                zr[4] = 0u; zr[5] = 0u; zr[6] = 0u; zr[7] = 0u;
            }
        }
        // SFPU xn = x * rx * w -> BF16 (0 soft-float ops!)
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
        sfpu_setup_f32(true);
        sfpu_unpack_f32_pipelined(TT_DS41_L1_MHC_W_ADDR, 1u, 0u, false);
        sfpu_unpack_f32_pipelined(TT_DS41_L1_VER_X_ADDR, T, 4u, true);
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, eo));            // w
            for (uint32_t t = 0u; t < T; ++t) {
                const uint32_t dr = 4u + t * 4u + eo;
                sfpu_load_f32_imm<2u>(ps[t].r_x);
                TTI_SFPMUL(3u, 2u, 9u, 1u, 0u);                           // w * rx
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));        // x[t]
                TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);                           // x[t] * (w * rx)
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
            }
        }
        sfpu_pack_blocks(4u, T, kXnFlat);
        FENCE_L1();
        for (uint32_t t = 0u; t < T; ++t) {
            const uint32_t *sr = (const uint32_t *)(kXnFlat + t * 128u);
            for (uint32_t k4 = 0u; k4 < 4u; ++k4) {
                uint32_t *dr = (uint32_t *)(xn + (k4 * 8u + t) * 16u);
                for (uint32_t w = 0u; w < 8u; ++w) dr[w] = sr[k4 * 8u + w];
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

// Phase S3-B: 32-lane Tensix SFPU mHC post on owners (replaces 13,824 RV32IM soft-float ops with 120 SFPU cycles!)
[[gnu::noinline]] static void ds41_ver_mhc_post_owner(uint32_t T, uint32_t y_base) {
    const uint32_t o = g_cfg.helper_idx;
    const uint32_t c_o = o / 20u, loc_o = (o % 20u) * TT_DS41_MHC_DIMS;
    const auto *ps = (const Ds41MhcParams *)TT_DS41_L1_VER_MHC_PARAMS_ADDR;
    float *pre_all = (float *)TT_DS41_L1_VER_PRE_ADDR;
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
    sfpu_setup_f32(false);
    for (uint32_t t = 0u; t < T; ++t) {
        const uint32_t ht_addr = TT_DS41_L1_VER_H_ADDR + t * 1024u;
        const uint32_t yt_addr = y_base + (c_o * T + t) * (TT_DS41_DIM_CHIP * 4u) + loc_o * 4u;
        const Ds41MhcParams &p = ps[t];
        sfpu_unpack_f32_pipelined(ht_addr, 4u, 0u, false);
        sfpu_unpack_f32_pipelined(yt_addr, 1u, 16u, true);
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 0u + eo));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 4u + eo));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 8u + eo));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 12u + eo));
            tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, 16u + eo));
            for (uint32_t k = 0u; k < TT_DS41_HC; ++k) {
                sfpu_load_f32_imm<6u>(p.comb[0u + k]); TTI_SFPMUL(6u, 0u, 9u, 5u, 0u);
                sfpu_load_f32_imm<6u>(p.comb[4u + k]); TTI_SFPMAD(6u, 1u, 5u, 5u, 0u);
                sfpu_load_f32_imm<6u>(p.comb[8u + k]); TTI_SFPMAD(6u, 2u, 5u, 5u, 0u);
                sfpu_load_f32_imm<6u>(p.comb[12u + k]); TTI_SFPMAD(6u, 3u, 5u, 5u, 0u);
                sfpu_load_f32_imm<6u>(p.post[k]);       TTI_SFPMAD(6u, 4u, 5u, 5u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(5u, 3u, 0u, 20u + k * 4u + eo));
            }
        }
        sfpu_pack_blocks(20u, 4u, ht_addr);
        for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
            pre_all[t * TT_DS41_HC + j] = p.pre[j];
        }
    }
    FENCE_L1();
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

// Phase S1-3: Batched multi-row Engram add (layers 1 & 14): reads wkv (41.8 MB) ONCE across all T rows instead of T times!
[[gnu::noinline, gnu::optimize("Os")]] static void ds41_ver_engram(const Ds41TailDesc &ed, const Ds41VerifyDesc &v, uint32_t k_idx) {
    const bool helper = !g_cfg.is_lead;
    const bool owner = ds41_mhc_is_owner();
    const bool root = g_cfg.core_idx == 0u;
    const uint32_t o = g_cfg.helper_idx, c = g_cfg.chip_idx, T = v.T;
    if (owner) {
        for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
            noc_read_async(g_cfg.dram_coord[0], ed.qk_dram + (j * TT_DS41_DIM + o * TT_DS41_MHC_DIMS) * 4u,
                           TT_DS41_L1_ENG_QK_ADDR + j * 256u, 256u, ID_PREFETCH);
        }
    }
    // 1: 64 helpers pack [T][6144] BF16 -> X_ACT [384 kt][8][16] BF16 (96 KB)
    ++g_round;
    uint32_t seq = g_round;
    if (helper && o < 64u) {
        const uint32_t kt0 = o * 6u;
        for (uint32_t t = 0u; t < T; ++t) {
            noc_read_async(g_cfg.dram_coord[0],
                           v.engram_dram + (k_idx * T + t) * (TT_DS41_ENGRAM_IN * 2u) + kt0 * 32u,
                           TT_DS41_L1_W_STAGE_ADDR + t * 192u, 192u, ID_SYNC);
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        uint32_t *dst = (uint32_t *)TT_DS41_L1_GEN_SCRATCH_ADDR;          // 6 kt x 8 rows x 8 u32 = 384 u32 = 1,536 B
        for (uint32_t i = 0u; i < 6u * 8u * 8u; ++i) {
            dst[i] = 0u;
        }
        for (uint32_t t = 0u; t < T; ++t) {
            const uint32_t *sr = (const uint32_t *)(TT_DS41_L1_W_STAGE_ADDR + t * 192u);
            for (uint32_t k6 = 0u; k6 < 6u; ++k6) {
                uint32_t *dr = dst + (k6 * 8u + t) * 8u;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    dr[w] = sr[k6 * 8u + w];
                }
            }
        }
        FENCE_L1();
        round_contribute(TT_DS41_L1_GEN_SCRATCH_ADDR, TT_BM_L1_X_ACT_ADDR + o * 1536u, 1536u, o, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(64u, seq);
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, (TT_DS41_ENGRAM_IN / 16u) * 256u);
        round_release(seq);
    } else {
        wait_round(seq);
    }
    // 2: wkv (400 strips, K=6144, BFP8) in 4 8-ch-aligned chunks (104, 104, 104, 88; 4 x 104 x 8 x 64 = 213 KB < 360 KB) -> VER_ENG_KV
    static constexpr uint32_t kEngStart[4] = {0u, 104u, 208u, 312u};
    static constexpr uint32_t kEngCnt[4] = {104u, 104u, 104u, 88u};
    for (uint32_t chunk = 0u; chunk < 4u; ++chunk) {
        const uint32_t s0 = kEngStart[chunk], n_st = kEngCnt[chunk];
        const uint32_t kHStride = n_st * T * 64u;
        ++g_round;
        seq = g_round;
        if (helper) {
            ds41_ver_mv_helpers(ed.wkv_dram + (s0 >> 3) * ed.wkv_sb, TT_DS41_ENGRAM_IN, n_st, TT_Q38_WFMT_BFP8, ed.wkv_sb,
                                TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, n_st, TT_BM_L1_SUB_BUF_ADDR + c * kHStride, T,
                                false, false);
            round_contribute(0u, 0u, 0u, o, seq);
            wait_round(seq);
        } else if (root) {
            round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, kHStride, seq);
        } else {
            wait_round(seq);
        }
        if (owner) {
            const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR;
            float *eng_kv = (float *)TT_DS41_L1_VER_ENG_KV_ADDR;          // [T][5][64] F32
            for (uint32_t j = 0u; j < TT_DS41_HC + 1u; ++j) {
                for (uint32_t d4 = 0u; d4 < 4u; ++d4) {
                    const uint32_t gs = j * 320u + o * 4u + d4;
                    const uint32_t cc = gs / TT_DS41_ENG_STRIPS;
                    const uint32_t sc = gs % TT_DS41_ENG_STRIPS;
                    if (sc >= s0 && sc < s0 + n_st) {
                        const uint32_t ls = sc - s0;
                        const float *sb = ag + (cc * n_st + ls) * T * 16u;
                        for (uint32_t t = 0u; t < T; ++t) {
                            float *dp = eng_kv + (t * 5u + j) * TT_DS41_MHC_DIMS + d4 * 16u;
                            const float *sp = sb + t * 16u;
                            for (uint32_t l = 0u; l < 16u; ++l) {
                                dp[l] = sp[l];
                            }
                        }
                    }
                }
            }
        }
    }
    // 3: Owners compute partials for all T tokens -> Root computes T gates -> owners add gate * value
    ++g_round;
    seq = g_round;
    if (owner) {
        noc_wait_id(NOC0_BASE, ID_PREFETCH);
        const float *h_all = (const float *)TT_DS41_L1_VER_H_ADDR;
        const float *eng_kv = (const float *)TT_DS41_L1_VER_ENG_KV_ADDR;
        const float *qk = (const float *)TT_DS41_L1_ENG_QK_ADDR;
        float *part_all = (float *)TT_DS41_L1_VER_PART_ADDR;
        for (uint32_t t = 0u; t < T; ++t) {
            ds41_engram_owner_partials(h_all + t * (TT_DS41_HC * TT_DS41_MHC_DIMS), eng_kv + t * 5u * TT_DS41_MHC_DIMS, qk,
                                       part_all + t * 32u);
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
        float *gs = (float *)TT_DS41_L1_VER_MHC_PSRC_ADDR;
        for (uint32_t t = 0u; t < T; ++t) {
            ds41_engram_gates((const float *)(TT_BM_L1_SUB_BUF_ADDR + t * (TT_DS41_MHC_OWNERS * 128u)), TT_DS41_MHC_OWNERS,
                              ed.eps, gs + t * TT_DS41_HC);
        }
        FENCE_L1();
        mcast_all_src_dst(TT_DS41_L1_VER_MHC_PSRC_ADDR, TT_DS41_L1_VER_MHC_PARAMS_ADDR, 128u);
        round_release(seq);
    } else {
        wait_round(seq);
    }
    if (owner) {
        float *h_all = (float *)TT_DS41_L1_VER_H_ADDR;
        const float *eng_kv = (const float *)TT_DS41_L1_VER_ENG_KV_ADDR;
        const float *gs = (const float *)TT_DS41_L1_VER_MHC_PARAMS_ADDR;
        for (uint32_t t = 0u; t < T; ++t) {
            ds41_engram_owner_add(h_all + t * (TT_DS41_HC * TT_DS41_MHC_DIMS),
                                  eng_kv + (t * 5u + TT_DS41_HC) * TT_DS41_MHC_DIMS, gs + t * TT_DS41_HC);
        }
    }
}

// Phase S1-3: T-batched sparse indexer scoring + T-parallel radix top-512 + 1-shot ETH AG + T-parallel merge (zero Shell sort!).
// Runs when !multi, T > 1, all T tokens are scored (n_cmp_0 > 512), and n_cmp_max <= 16384 (no candidate-block filter).
// Expects ix_q[T][32][128] F32 at SUB_BUF + 0x20000 and ix_w[T][32] F32 at SUB_BUF + 0x38000 on every core.
[[gnu::noinline, gnu::optimize("Os")]] static void ds41_ver_a3b_batched(const Ds41AttnDesc &a, const Ds41VerifyDesc &v, uint32_t n_cmp_max) {
    const bool helper = !g_cfg.is_lead;
    const bool root = g_cfg.core_idx == 0u;
    const uint32_t c = g_cfg.chip_idx, T = v.T;
    constexpr uint32_t kIxQBase = TT_BM_L1_SUB_BUF_ADDR + 0x20000u;       // [T][32][128] F32 (<= 128 KB: 0x20000..0x40000)
    constexpr uint32_t kIxWBase = TT_BM_L1_SUB_BUF_ADDR + 0x40000u;       // [T][32] F32 (<= 1,024 B)
    const uint32_t r0 = ds41_quarter_lo(n_cmp_max, c), r1 = ds41_quarter_lo(n_cmp_max, c + 1u);
    const uint32_t nblk = (r1 - r0 + 15u) / 16u;
    uint32_t n_cmp_t[TT_DS41_MAX_VER];
    for (uint32_t t = 0u; t < T; ++t) {
        n_cmp_t[t] = (ds41_ver_pos(v, t) + 1u) / a.ratio;
    }

    // 1a (Phase S1.5/S3): 2*T parallel helpers pack kQs (16 heads/helper -> 10x faster!) -> Root SUB_BUF+0x41000 -> mcast
    constexpr uint32_t kQsShared = TT_BM_L1_SUB_BUF_ADDR + 0x41000u;      // T x 8 KB <= 64 KB (0x41000..0x51000 <= 0x58000!)
    ++g_round;
    uint32_t seq = g_round;
    if (helper && g_cfg.helper_idx < 2u * T) {
        const uint32_t hh_g = g_cfg.helper_idx, t = hh_g >> 1, half_h = hh_g & 1u;
        const float *qs = (const float *)(kIxQBase + t * 16384u);
        const float *cs_t = ds41_ver_rope(t, 1u);
        float *qr = (float *)(TT_DS41_L1_W_STAGE_ADDR + 0x2000u);
        uint16_t *st = (uint16_t *)TT_DS41_L1_W_STAGE_ADDR;
        for (uint32_t row = 0u; row < 16u; ++row) {
            const uint32_t hh = half_h * 16u + row;
            for (uint32_t d = 0u; d < TT_DS41_INDEX_DIM; ++d) {
                qr[d] = qs[hh * TT_DS41_INDEX_DIM + d];
            }
            ds41_rope_tail128(qr, cs_t);
            for (uint32_t d = 0u; d < TT_DS41_INDEX_DIM; ++d) {
                st[ds41_bf16_strip_idx(row, d)] = q38_f32_to_bf16(qr[d]);
            }
        }
        FENCE_L1();
        round_contribute(TT_DS41_L1_W_STAGE_ADDR, kQsShared + hh_g * 4096u, 4096u, hh_g, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(2u * T, seq);
        mcast_all_src_dst(kQsShared, kQsShared, T * 8192u);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 1b: Active helpers (h < nblk) read ik_dram ONCE (16 rows/block), pack kKx ONCE, score all T queries -> score_ver_dram
    ++g_round;
    seq = g_round;
    if (helper) {
        if (g_cfg.helper_idx < nblk) {
            constexpr uint32_t kKx = TT_DS41_L1_W_STAGE_ADDR + 0xE000u;       // 4 KB (16 rows)
            constexpr uint32_t kRaw = TT_DS41_L1_W_STAGE_ADDR + 0x10000u;     // 4 KB (16 rows)
            constexpr uint32_t kS0 = TT_DS41_L1_GEN_SCRATCH_ADDR;             // 1 KB
            constexpr uint32_t kS1 = TT_DS41_L1_GEN_SCRATCH_ADDR + 2048u;     // 1 KB
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(TT_Q38_WFMT_BF16, TT_DS41_INDEX_DIM / 16u, kKx, true, false);
            const uint32_t *raw32 = (const uint32_t *)kRaw;
            uint16_t *kx = (uint16_t *)kKx;
            const float *s0 = (const float *)kS0, *s1 = (const float *)kS1;
            for (uint32_t b = g_cfg.helper_idx; b < nblk; b += g_cfg.num_helpers) {
                const uint32_t rb = r0 + b * 16u;
                const uint32_t nr = (r1 - rb < 16u) ? (r1 - rb) : 16u;
                for (uint32_t i = 0u; i < nr; ++i) {
                    const uint32_t r = rb + i;
                    noc_read_async(g_cfg.dram_coord[r & 7u], a.ik_dram + (r >> 3) * 256u, kRaw + i * 256u, 256u, ID_SYNC);
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);
                const uint32_t ng = (nr + 7u) >> 3;
                for (uint32_t i = 0u; i < ng * 8u; ++i) {
                    const bool on = i < nr;
                    const uint32_t *rk = raw32 + i * 64u;
                    for (uint32_t kt = 0u; kt < 8u; ++kt) {
                        uint32_t *dst = (uint32_t *)(kx + (((i >> 3) * 8u + kt) * 8u + (i & 7u)) * 16u);
                        const uint32_t *src = rk + kt * 8u;
                        for (uint32_t ww = 0u; ww < 8u; ++ww) {
                            dst[ww] = on ? src[ww] : 0u;
                        }
                    }
                }
                FENCE_L1();
                for (uint32_t t = 0u; t < T; ++t) {
                    const uint32_t qst_addr = kQsShared + t * 8192u;
                    mvmul_strip_groups<true>(qst_addr, kKx, 8u * 256u, kS0, 512u, 8u, TT_Q38_WFMT_BF16, nr);
                    mvmul_strip_groups<true>(qst_addr + 4096u, kKx, 8u * 256u, kS1, 512u, 8u, TT_Q38_WFMT_BF16, nr);
                    const float *w = (const float *)(kIxWBase + t * 128u);
                    const uint32_t nc_t = n_cmp_t[t];
                    float *sc = (float *)(TT_DS41_L1_ATT_PART_ADDR + t * 128u);
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        if (i >= nr || rb + i >= nc_t) {
                            sc[i] = TT_DS41_ATTN_NEG_INF;
                            continue;
                        }
                        float s = 0.0f;
                        const float *d0 = s0 + i * 16u, *d1 = s1 + i * 16u;
                        for (uint32_t hh = 0u; hh < 16u; ++hh) {
                            s = s + (d0[hh] > 0.0f ? d0[hh] : 0.0f) * w[hh];
                        }
                        for (uint32_t hh = 0u; hh < 16u; ++hh) {
                            s = s + (d1[hh] > 0.0f ? d1[hh] : 0.0f) * w[16u + hh];
                        }
                        sc[i] = s;
                    }
                    FENCE_L1();
                    uint32_t ch, addr;
                    ds41_grp_addr(v.score_ver_dram + t * v.score_ver_stride, b, ch, addr);
                    noc_write_async(g_cfg.dram_coord[ch], addr, TT_DS41_L1_ATT_PART_ADDR + t * 128u, 64u, ID_SYNC);
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
        }
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(g_cfg.num_helpers, seq);
        ds41_prof(DS41_PD_A3B_SCORE);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 2: T parallel helpers (h = 0..T-1) run per-chip radix top-512 -> Root SUB_BUF[c][T][4096 B], then 1-shot ETH all-gather!
    const uint32_t kPairChipStride = T * 4096u;
    ++g_round;
    seq = g_round;
    if (helper && g_cfg.helper_idx < T) {
        const uint32_t t = g_cfg.helper_idx;
        const uint32_t nc_t = n_cmp_t[t];
        const uint32_t n_loc = (nc_t > r0) ? (((nc_t < r1) ? nc_t : r1) - r0) : 0u;
        const uint32_t sc_dram = v.score_ver_dram + t * v.score_ver_stride;
        float *buf = (float *)TT_DS41_L1_W_STAGE_ADDR;                    // 4 KB
        uint32_t *hist = (uint32_t *)(TT_DS41_L1_W_STAGE_ADDR + 0x1000u); // 1 KB
        auto *pairs = (Ds41ScoreRow *)(TT_DS41_L1_W_STAGE_ADDR + 0x2000u);// 4 KB
        uint32_t prefix = 0u, pmask = 0u, need = TT_DS41_INDEX_TOPK;
        if (n_loc > TT_DS41_INDEX_TOPK) {
            for (int32_t shift = 24; shift >= 0; shift -= 8) {
                for (uint32_t b = 0u; b < 256u; ++b) {
                    hist[b] = 0u;
                }
                for (uint32_t i0 = 0u; i0 < n_loc; i0 += 1024u) {
                    const uint32_t cnt = (n_loc - i0 < 1024u) ? (n_loc - i0) : 1024u;
                    ds41_root_load_vals(sc_dram, i0, cnt, buf);
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        const uint32_t key = ds41_fkey(buf[j]);
                        if ((key & pmask) == prefix) {
                            ++hist[(key >> uint32_t(shift)) & 255u];
                        }
                    }
                }
                uint32_t acc = 0u, bin = 255u;
                while (acc + hist[bin] < need) {
                    acc += hist[bin];
                    --bin;
                }
                need -= acc;
                prefix |= bin << uint32_t(shift);
                pmask |= 0xFFu << uint32_t(shift);
            }
        }
        uint32_t m = 0u;
        for (uint32_t i0 = 0u; i0 < n_loc; i0 += 1024u) {
            const uint32_t cnt = (n_loc - i0 < 1024u) ? (n_loc - i0) : 1024u;
            ds41_root_load_vals(sc_dram, i0, cnt, buf);
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint32_t key = ds41_fkey(buf[j]);
                bool take = n_loc <= TT_DS41_INDEX_TOPK || key > prefix;
                if (!take && key == prefix && need > 0u) {
                    take = true;
                    --need;
                }
                if (take) {
                    pairs[m++] = Ds41ScoreRow{buf[j], r0 + i0 + j};
                }
            }
        }
        for (uint32_t i = m; i < TT_DS41_INDEX_TOPK; ++i) {
            pairs[i] = Ds41ScoreRow{TT_DS41_ATTN_NEG_INF, 0xFFFFFFFFu};
        }
        FENCE_L1();
        round_contribute(TT_DS41_L1_W_STAGE_ADDR + 0x2000u, TT_BM_L1_SUB_BUF_ADDR + c * kPairChipStride + t * 4096u, 4096u, t, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(T, seq);
        ds41_prof(DS41_PD_A3B_RADIX);
        bm_ring_ag_prime(TT_BM_L1_SUB_BUF_ADDR, kPairChipStride);
        bm_ag_and_mcast_root(TT_BM_L1_SUB_BUF_ADDR, kPairChipStride);
        ds41_prof(DS41_PD_A3B_AG);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 3: T parallel helpers (h = 0..T-1) merge the 4 chips' top-512 lists (already ascending by row -> zero Shell sort!) -> VER_TOPK
    ++g_round;
    seq = g_round;
    if (helper && g_cfg.helper_idx < T) {
        const uint32_t t = g_cfg.helper_idx;
        const uint32_t nc_t = n_cmp_t[t];
        auto *cand = (Ds41ScoreRow *)TT_DS41_L1_W_STAGE_ADDR;             // 16 KB
        uint32_t *keys = (uint32_t *)(TT_DS41_L1_W_STAGE_ADDR + 0x4000u); // 8 KB
        uint32_t *hist = (uint32_t *)(TT_DS41_L1_W_STAGE_ADDR + 0x6000u); // 1 KB
        uint32_t *tk = (uint32_t *)(TT_DS41_L1_W_STAGE_ADDR + 0x8000u);   // 2,112 B
        uint32_t m = 0u;
        for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
            const auto *all = (const Ds41ScoreRow *)(TT_BM_L1_SUB_BUF_ADDR + cc * kPairChipStride + t * 4096u);
            for (uint32_t i = 0u; i < TT_DS41_INDEX_TOPK; ++i) {
                if (all[i].row < nc_t) {
                    cand[m] = all[i];
                    const float sc = all[i].score;
                    keys[m] = ds41_fkey((sc == 0.0f) ? 0.0f : sc);
                    ++m;
                }
            }
        }
        uint32_t prefix = 0u, pmask = 0u, need = TT_DS41_INDEX_TOPK;
        if (m > TT_DS41_INDEX_TOPK) {
            for (int32_t shift = 24; shift >= 0; shift -= 8) {
                for (uint32_t b = 0u; b < 256u; ++b) {
                    hist[b] = 0u;
                }
                for (uint32_t i = 0u; i < m; ++i) {
                    const uint32_t key = keys[i];
                    if ((key & pmask) == prefix) {
                        ++hist[(key >> uint32_t(shift)) & 255u];
                    }
                }
                uint32_t acc = 0u, bin = 255u;
                while (acc + hist[bin] < need) {
                    acc += hist[bin];
                    --bin;
                }
                need -= acc;
                prefix |= bin << uint32_t(shift);
                pmask |= 0xFFu << uint32_t(shift);
            }
        }
        uint32_t valid = 0u;
        for (uint32_t i = 0u; i < m; ++i) {
            const uint32_t key = keys[i];
            bool take = m <= TT_DS41_INDEX_TOPK || key > prefix;
            if (!take && key == prefix && need > 0u) {
                take = true;
                --need;
            }
            if (take) {
                tk[1u + valid++] = cand[i].row;
            }
        }
        tk[0] = valid;
        FENCE_L1();
        round_contribute(TT_DS41_L1_W_STAGE_ADDR + 0x8000u, TT_DS41_L1_VER_TOPK_ADDR + t * 2112u, 2112u, t, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(T, seq);
        mcast_all_src_dst(TT_DS41_L1_VER_TOPK_ADDR, TT_DS41_L1_VER_TOPK_ADDR, T * 2112u);
        ds41_prof(DS41_PD_A3B_MERGE);
        round_release(seq);
    } else {
        wait_round(seq);
    }
}

// Multi-row attention sub-block (T = 1..6):
//   - Step 1 (wq_a+wkv+cmp+ixp), Step 3 (wq_b), Step 3b (ix_wq_b), Step 6 (wo_a), Step 7-8 (wo_b): 1 batched FPU pass (rows = T).
//   - Step 2 (ring + backup + compressor + cmp_snap + ix_wk): sequential t = 0..T-1 with 16-helper parallel ix_wk.
//   - Step 3b score/select + Step 4-5 FPU attention: per-token reusing exact ds41_attn_step3b_score_merge & ds41_attn_step4_5_core
//     with exact ring_bak resolution for overwritten sliding-window slots.
[[gnu::noinline, gnu::optimize("Os")]] static void ds41_ver_attn_layer(const Ds41AttnDesc &a, const Ds41VerifyDesc &v, uint32_t layer) {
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

    // 2 (Phase S1.5): 2*T+1 parallel helpers: [0..T-1] KV/ring, [T..2*T-1] q_norm directly into Root X_ACT, [2*T] zero trailing rows T..7!
    constexpr uint32_t kKeyL1 = TT_DS41_L1_ROOT_VEC_ADDR + (2816u + TT_DS41_HEAD_DIM) * 4u;
    constexpr uint32_t kIxWSave = TT_DS41_L1_ROOT_VEC_ADDR + 14336u;   // root private: [6][32] F32 = 768 B (fits in 16 KB ROOT_VEC)
    ++g_round;
    seq = g_round;
    if (helper && g_cfg.helper_idx <= 2u * T) {
        const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR;
        if (g_cfg.helper_idx < T) {
            const uint32_t t = g_cfg.helper_idx;
            const uint32_t pos_t = ds41_ver_pos(v, t), slot = pos_t % TT_DS41_WINDOW;
            const uint32_t ring_t = a.ring_dram + (multi ? v.tok_slot[t] * gd.slot_ring_stride : 0u);
            const float *cs_t = ds41_ver_rope(t, compressed ? 1u : 0u);
            const bool do_ring_bak = !multi && (T > 1u || do_bak);
            if (do_ring_bak) {
                noc_read_async(g_cfg.dram_coord[slot & 7u], ring_t + (slot >> 3) * 1024u, TT_DS41_L1_W_STAGE_ADDR + 0x2000u,
                               1024u, ID_SYNC);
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
            FENCE_L1();
            if (do_ring_bak) {
                noc_wait_id(NOC0_BASE, ID_SYNC);
                noc_write_async(g_cfg.dram_coord[0], ring_bak_layer + t * 1024u, TT_DS41_L1_W_STAGE_ADDR + 0x2000u, 1024u, ID_SYNC);
            }
            // SFPU RMSNorm(kv[512]) * wkn -> FP32 (8 SFPU blocks, replaces 1,536 soft-float ops!)
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            sfpu_setup_f32(false);
            sfpu_unpack_f32_pipelined(TT_DS41_L1_W_STAGE_ADDR, 8u, 0u, false);
            sfpu_unpack_f32_pipelined(TT_DS41_L1_ATT_MISC_ADDR + TT_DS41_ATT_MISC_KVN * 4u, 8u, 32u, true);
            TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
            TTI_SFPLOAD(0u, 3u, 0u, 0u); TTI_SFPMUL(0u, 0u, 9u, 6u, 0u);
            TTI_SFPLOAD(0u, 3u, 0u, 2u); TTI_SFPMUL(0u, 0u, 9u, 7u, 0u);
            for (uint32_t b = 1u; b < 8u; ++b) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, b * 4u));
                TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, b * 4u + 2u));
                TTI_SFPMAD(0u, 0u, 7u, 7u, 0u);
            }
            const float ss_k = sfpu_reduce_l67_scalar(TT_DS41_L1_W_STAGE_ADDR + 0x3000u, 64u);
            const float rk = q38_rsqrtf(ss_k * (1.0f / float(TT_DS41_HEAD_DIM)) + eps);
            sfpu_load_f32_imm<2u>(rk);
            for (uint32_t b = 0u; b < 8u; ++b) {
                for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                    const uint32_t dr = b * 4u + eo;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 32u + dr));
                    TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
                    TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
                }
            }
            sfpu_pack_blocks(0u, 8u, TT_DS41_L1_W_STAGE_ADDR);
            FENCE_L1();
            ds41_rope_tail(kv, cs_t, false);
            uint16_t *kvb = (uint16_t *)(TT_DS41_L1_W_STAGE_ADDR + 0x1000u);
            for (uint32_t i = 0u; i < TT_DS41_HEAD_DIM; ++i) {
                kvb[i] = q38_f32_to_bf16(kv[i]);
            }
            FENCE_L1();
            if (do_ring_bak) noc_wait_id(NOC0_BASE, ID_SYNC);
            noc_write_async(g_cfg.dram_coord[slot & 7u], ring_t + (slot >> 3) * 1024u, TT_DS41_L1_W_STAGE_ADDR + 0x1000u,
                            1024u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        } else if (g_cfg.helper_idx < 2u * T) {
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
            FENCE_L1();
            // SFPU RMSNorm(qa[1280]) * wqn -> BF16 (20 SFPU blocks, replaces 3,840 soft-float ops!)
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            sfpu_setup_f32(false);
            sfpu_unpack_f32_pipelined(TT_DS41_L1_W_STAGE_ADDR, 20u, 0u, false);
            sfpu_unpack_f32_pipelined(TT_DS41_L1_ATT_MISC_ADDR + TT_DS41_ATT_MISC_QN * 4u, 20u, 80u, true);
            TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
            TTI_SFPLOAD(0u, 3u, 0u, 0u); TTI_SFPMUL(0u, 0u, 9u, 6u, 0u);
            TTI_SFPLOAD(0u, 3u, 0u, 2u); TTI_SFPMUL(0u, 0u, 9u, 7u, 0u);
            for (uint32_t b = 1u; b < 20u; ++b) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, b * 4u));
                TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, b * 4u + 2u));
                TTI_SFPMAD(0u, 0u, 7u, 7u, 0u);
            }
            const float ss_q = sfpu_reduce_l67_scalar(TT_DS41_L1_W_STAGE_ADDR + 0x3000u, 160u);
            const float rq = q38_rsqrtf(ss_q * (1.0f / float(TT_DS41_Q_LORA)) + eps);
            sfpu_setup_f32(true);
            sfpu_load_f32_imm<2u>(rq);
            for (uint32_t b = 0u; b < 20u; ++b) {
                for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                    const uint32_t dr = b * 4u + eo;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 80u + dr));
                    TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
                    TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
                }
            }
            sfpu_pack_blocks(0u, 20u, TT_DS41_L1_W_STAGE_ADDR + 0x2000u);
            FENCE_L1();
            for (uint32_t kt = 0u; kt < TT_DS41_Q_LORA / 16u; ++kt) {
                noc_write_async(g_cfg.root_noc0, TT_BM_L1_X_ACT_ADDR + (kt * 8u + t) * 32u,
                                TT_DS41_L1_W_STAGE_ADDR + 0x2000u + kt * 32u, 32u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        } else {
            // Helper 2*T zeroes trailing rows [T..7] of all 80 X_ACT tiles in parallel with KV/q_norm!
            const uint32_t zbytes = (8u - T) * 32u;
            if (zbytes > 0u) {
                uint32_t *z = (uint32_t *)TT_DS41_L1_W_STAGE_ADDR;
                for (uint32_t w = 0u; w < zbytes / 4u; ++w) z[w] = 0u;
                FENCE_L1();
                for (uint32_t kt = 0u; kt < TT_DS41_Q_LORA / 16u; ++kt) {
                    noc_write_async(g_cfg.root_noc0, TT_BM_L1_X_ACT_ADDR + (kt * 8u + T) * 32u,
                                    TT_DS41_L1_W_STAGE_ADDR, zbytes, ID_SYNC);
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
            round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        }
        wait_round(seq);
    } else if (root) {
        round_collect(2u * T + 1u, seq);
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

    // 2b: Batched compressor + 64-helper single-round ix_wk + cmp_snap (only on the 8 kv_src layers)
    if (kv_src && !multi) {
        constexpr uint32_t kLatAll = TT_BM_L1_SUB_BUF_ADDR + 0x20000u;    // <= 6 x 2 KB = 12 KB pre-RoPE normed latents
        constexpr uint32_t kKeyParts = TT_BM_L1_SUB_BUF_ADDR + 0x30000u;  // 64 x 64 B = 4 KB ix_wk partial dots
        uint32_t n_done = 0u;
        uint32_t done_tok[TT_DS41_MAX_VER];
        uint32_t done_row[TT_DS41_MAX_VER];
        for (uint32_t t = 0u; t < T; ++t) {
            const uint32_t pos_t = ds41_ver_pos(v, t);
            if (a.ratio == 1u || (pos_t & 1u) == 1u) {
                done_tok[n_done] = t;
                done_row[n_done] = pos_t / a.ratio;
                ++n_done;
            }
        }
        ++g_round;
        seq = g_round;
        if (root) {
            const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR;
            const Ds41AttnDesc a_slot = ds41_ver_attn_for(a, gd, v, 0u);
            float *ckv = (float *)TT_DS41_L1_ROOT_VEC_ADDR + TT_DS41_Q_LORA + TT_DS41_HEAD_DIM;
            float *csc = ckv + TT_DS41_HEAD_DIM;
            float *st = (float *)TT_DS41_L1_ROOT_STATE_ADDR;
            if (a.ratio == 2u) {
                noc_read_async(g_cfg.dram_coord[0], a_slot.state_dram, TT_DS41_L1_ROOT_STATE_ADDR, TT_DS41_CMP_STATE_BYTES, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
            const uint32_t ns = a.cmp_n;
            const float *cn = misc + TT_DS41_ATT_MISC_CMPN;
            uint32_t di_out = 0u;
            for (uint32_t t = 0u; t < T; ++t) {
                const uint32_t pos_t = ds41_ver_pos(v, t);
                for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                    const float *g = ag + cc * kStep1 * T * 16u;
                    for (uint32_t s = 0u; s < ns; ++s) {
                        const float *sr = g + ((kWa + s) * T + t) * 16u;
                        float *dst = (s < 8u) ? (ckv + cc * 128u + s * 16u) : (csc + cc * 128u + (s - 8u) * 16u);
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            dst[l] = sr[l];
                        }
                    }
                }
                bool done = (a.ratio == 1u);
                float *lat = (float *)(kLatAll + di_out * 2048u);
                if (a.ratio == 2u) {
                    const uint32_t sl = pos_t & 1u;
                    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                        st[sl * TT_DS41_HEAD_DIM + d] = ckv[d];
                        st[(2u + sl) * TT_DS41_HEAD_DIM + d] = csc[d];
                    }
                    if (do_bak) {
                        FENCE_L1();
                        noc_write_async(g_cfg.dram_coord[0], cmp_snap_layer + t * TT_DS41_CMP_STATE_BYTES,
                                        TT_DS41_L1_ROOT_STATE_ADDR, TT_DS41_CMP_STATE_BYTES, ID_SYNC);
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                    }
                    if (sl == 1u) {
                        ds41_cmp_pool2(st, st + 2u * TT_DS41_HEAD_DIM, lat);
                        done = true;
                    }
                } else {
                    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                        lat[d] = ckv[d];
                    }
                }
                if (done) {
                    const float r = ds41_rms_scale(lat, TT_DS41_HEAD_DIM, 1.0f / float(TT_DS41_HEAD_DIM), eps);
                    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                        lat[d] = lat[d] * r * cn[d];
                    }
                    float *lrope = (float *)TT_DS41_L1_ROOT_VEC_ADDR + 2816u;
                    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                        lrope[d] = lat[d];
                    }
                    ds41_rope_tail(lrope, ds41_ver_rope(t, a.ratio == 2u ? 2u : 1u), false);
                    uint16_t *lb = (uint16_t *)(TT_DS41_L1_ATT_OUT_ADDR + (di_out & 1u) * 1024u);
                    if (di_out >= 2u) {
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                    }
                    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                        lb[d] = q38_f32_to_bf16(lrope[d]);
                    }
                    FENCE_L1();
                    const uint32_t row = done_row[di_out];
                    noc_write_async(g_cfg.dram_coord[row & 7u], a_slot.ckv_dram + (row >> 3) * 1024u,
                                    TT_DS41_L1_ATT_OUT_ADDR + (di_out & 1u) * 1024u, 1024u, ID_SYNC);
                    ++di_out;
                }
            }
            if (a.ratio == 2u) {
                FENCE_L1();
                noc_write_async(g_cfg.dram_coord[0], a_slot.state_dram, TT_DS41_L1_ROOT_STATE_ADDR, TT_DS41_CMP_STATE_BYTES, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            if (ix_src && n_done > 0u) {
                FENCE_L1();
                mcast_all_src_dst(kLatAll, kLatAll, n_done * 2048u);
            }
            round_release(seq);
        } else {
            wait_round(seq);
        }
        if (ix_src && n_done > 0u) {
            ++g_round;
            seq = g_round;
            if (helper && g_cfg.helper_idx < 64u) {
                const uint32_t h64 = g_cfg.helper_idx;
                noc_read_async(g_cfg.dram_coord[0], a.ixk_dram + (h64 * 2u) * TT_DS41_HEAD_DIM * 2u,
                               TT_DS41_L1_W_STAGE_ADDR, 2u * TT_DS41_HEAD_DIM * 2u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                const uint16_t *w0 = (const uint16_t *)TT_DS41_L1_W_STAGE_ADDR;
                const uint16_t *w1 = w0 + TT_DS41_HEAD_DIM;
                float *kout = (float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
                for (uint32_t j = 0u; j < n_done; ++j) {
                    const float *lat = (const float *)(kLatAll + j * 2048u);
                    float a0 = 0.0f, a1 = 0.0f;
                    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                        const float lv = lat[d];
                        a0 = a0 + lv * q38_bf16_to_f32(w0[d]);
                        a1 = a1 + lv * q38_bf16_to_f32(w1[d]);
                    }
                    kout[j * 2u + 0u] = a0;
                    kout[j * 2u + 1u] = a1;
                }
                FENCE_L1();
                round_contribute(TT_DS41_L1_GEN_SCRATCH_ADDR, kKeyParts + h64 * 64u, 64u, h64, seq);
                wait_round(seq);
            } else if (root) {
                round_collect(64u, seq);
                const Ds41AttnDesc a_slot = ds41_ver_attn_for(a, gd, v, 0u);
                const float *kn = misc + TT_DS41_ATT_MISC_IXKN;
                float *key = (float *)kKeyL1;
                for (uint32_t j = 0u; j < n_done; ++j) {
                    for (uint32_t h64 = 0u; h64 < 64u; ++h64) {
                        const float *kp = (const float *)(kKeyParts + h64 * 64u);
                        key[h64 * 2u + 0u] = kp[j * 2u + 0u];
                        key[h64 * 2u + 1u] = kp[j * 2u + 1u];
                    }
                    const float rk = ds41_rms_scale(key, TT_DS41_INDEX_DIM, 1.0f / float(TT_DS41_INDEX_DIM), eps);
                    for (uint32_t i = 0u; i < TT_DS41_INDEX_DIM; ++i) {
                        key[i] = key[i] * rk * kn[i];
                    }
                    ds41_rope_tail128(key, ds41_ver_rope(done_tok[j], a.ratio == 2u ? 2u : 1u));
                    uint16_t *kb = (uint16_t *)(TT_DS41_L1_ATT_OUT_ADDR + (j & 1u) * 256u);
                    if (j >= 2u) {
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                    }
                    for (uint32_t i = 0u; i < TT_DS41_INDEX_DIM; ++i) {
                        kb[i] = q38_f32_to_bf16(key[i]);
                    }
                    FENCE_L1();
                    const uint32_t row = done_row[j];
                    noc_write_async(g_cfg.dram_coord[row & 7u], a_slot.ik_dram + (row >> 3) * 256u,
                                    TT_DS41_L1_ATT_OUT_ADDR + (j & 1u) * 256u, 256u, ID_SYNC);
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);
                round_release(seq);
            } else {
                wait_round(seq);
            }
        }
    } else if (kv_src) {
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
                round_release(seq);
            } else {
                wait_round(seq);
            }
        }
    }
    ds41_prof(DS41_PD_A2);

    // 3: Batched wq_b (512 strips, K = 1280, rows = T) + fused RoPE + BF16 -> helpers 0..31 VER_Q_BUF (ZERO DRAM traffic!)
    ++g_round;
    seq = g_round;
    if (helper) {
        ds41_ver_wqb_to_qbuf(a.wqb_dram, a.wqb_sb, T, TT_DS41_L1_VER_ROPE_ADDR + (compressed ? 256u : 0u), 768u);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(g_cfg.num_helpers, seq);
        round_release(seq);
    } else {
        wait_round(seq);
    }
    ds41_prof(DS41_PD_A3);

    // 3b-q + 3b: Batched sparse indexer (fast_a3b when !multi, T>1, all scored, n_cmp_max <= 16384; exact fallback otherwise)
    uint32_t max_pos = 0u, min_pos = 0xFFFFFFFFu;
    for (uint32_t t = 0u; t < T; ++t) {
        const uint32_t pt = ds41_ver_pos(v, t);
        if (pt > max_pos) max_pos = pt;
        if (pt < min_pos) min_pos = pt;
    }
    const uint32_t n_cmp_max = ix_src ? ((max_pos + 1u) / a.ratio) : 0u;
    const uint32_t n_cmp_min = ix_src ? ((min_pos + 1u) / a.ratio) : 0u;
    const bool any_scored = ix_src && (n_cmp_max > TT_DS41_INDEX_TOPK);
    const bool fast_a3b = !multi && (T > 1u) && any_scored && (n_cmp_min > TT_DS41_INDEX_TOPK) &&
                          (n_cmp_max <= TT_DS41_CAND_ROWS) && (v.score_ver_dram != 0u);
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
            static_assert(4u * 64u * TT_DS41_MAX_VER * 64u <= TT_DS41_L1_ATT_PVPART_ADDR - TT_BM_L1_SUB_BUF_ADDR);
            const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR;
            if (fast_a3b) {
                for (uint32_t t = 0u; t < T; ++t) {
                    float *dst = (float *)(TT_BM_L1_SUB_BUF_ADDR + 0x20000u + t * 16384u);
                    for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                        const float *g = ag + cc * 64u * T * 16u;
                        for (uint32_t s = 0u; s < 64u; ++s) {
                            const float *sr = g + (s * T + t) * 16u;
                            for (uint32_t l = 0u; l < 16u; ++l) {
                                dst[cc * 1024u + s * 16u + l] = sr[l];
                            }
                        }
                    }
                    const uint32_t *ws = (const uint32_t *)(kIxWSave + t * 128u);
                    uint32_t *wd = (uint32_t *)(TT_BM_L1_SUB_BUF_ADDR + 0x40000u + t * 128u);
                    for (uint32_t i = 0u; i < TT_DS41_INDEX_HEADS; ++i) {
                        wd[i] = ws[i];
                    }
                }
            } else {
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
            }
        } else {
            wait_round(seq);
        }
        if (fast_a3b) {
            ++g_round;
            seq = g_round;
            if (root) {
                FENCE_L1();
                mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR + 0x20000u, TT_BM_L1_SUB_BUF_ADDR + 0x20000u, T * 16384u);
                mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR + 0x40000u, TT_BM_L1_SUB_BUF_ADDR + 0x40000u, T * 128u);
                round_release(seq);
            } else {
                wait_round(seq);
            }
        }
        ds41_prof(DS41_PD_A3B_Q);
    }

    if (ix_src) {
        if (fast_a3b) {
            const Ds41AttnDesc a_slot = ds41_ver_attn_for(a, gd, v, 0u);
            ds41_ver_a3b_batched(a_slot, v, n_cmp_max);
        } else {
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
    }

    // 4 + 5 + 6-repack (PHASE S1-1 ZERO-DRAM-RE-READ L1-TO-L1 ATTENTION):
    //   4p: 32 helpers transpose local VER_Q_BUF -> Q_strip[0..T_sub-1] (ZERO q_scr_dram!).
    //   4a: n_kc helpers read 8 full 1024-B KV rows ONCE from DRAM -> pack kKx into local VER_V_CACHE (0x142000) -> FPU QK.
    //   4b: 16 * T_sub helpers run branch-free window + compressed softmax -> P[0..T_sub-1].
    //   4c: 16 * n_pv_blk helpers read kVt directly from 4a helpers' VER_V_CACHE over L1 NoC (ZERO 64-B DRAM reads! ZERO kVt transpose!),
    //       run FPU PV -> pack directly into local VER_PV_OUT (0x144000, ZERO o_scr_dram!).
    //   4d: 64 helpers read PV partials from 4c helpers' VER_PV_OUT over L1 NoC, reduce + inv-RoPE -> Root wo_a X_ACT!
    constexpr uint32_t kUnionBase = TT_DS41_L1_MHC_PARTS_ADDR;            // SUB_BUF + 0x60000 (12 KB free up to VER_MHC_PARAMS 0x63000)
    constexpr uint32_t kUnionRows = kUnionBase + 16u;                     // u32[<=1024] (4 KB)
    constexpr uint32_t kUnionMask = kUnionBase + 0x1400u;                 // u8[<=1024]  (1 KB)
    constexpr uint32_t kSubCap = TT_DS41_L1_ATT_MISC_ADDR - TT_BM_L1_SUB_BUF_ADDR; // 376,832 B (0x5C000)
    static_assert(kUnionMask + 1024u <= TT_DS41_L1_VER_MHC_PARAMS_ADDR);
    // Phase S1.5: 4d's 64 helpers write rows 0..7 (incl. trailing zeros T..7) directly -> ZERO 128 KB Root zero loop!
    constexpr float kScale = 0.044194173824159216f;
    for (uint32_t t0 = 0u; t0 < T;) {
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
                const uint32_t sc_b = T_sub * n_kc_try * 512u;
                // Phase S3-B Zero-Split: n_tot <= 1024 (n_kc <= 128, n_pv <= 8); single-pass places Q in dead X_ACT!
                const bool one_pass = (t0 == 0u && T_sub == T);
                const bool mem_ok = one_pass ? (q_b <= 131072u && sc_b <= kSubCap && p_b <= kSubCap)
                                             : (q_b + sc_b <= kSubCap && p_b <= kSubCap);
                if (T_sub == 1u || (nu_ckv <= 1024u && n_tot_try <= 1024u && mem_ok)) {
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
        const uint32_t sc_stride = n_kc * 512u;
        const bool q_in_xact = (t0 == 0u && T_sub == T);
        const uint32_t q_base = q_in_xact ? TT_BM_L1_X_ACT_ADDR : TT_BM_L1_SUB_BUF_ADDR;
        const uint32_t sc_base = q_in_xact ? 0u : q_bytes;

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

        // 4p (Phase S3): 32 helpers transpose local VER_Q_BUF -> Q_strip[0..T_sub-1] into q_base (X_ACT if single-pass, else SUB_BUF)!
        ++g_round;
        seq = g_round;
        if (helper && g_cfg.helper_idx < 32u) {
            const uint32_t hh = g_cfg.helper_idx;
            for (uint32_t lt = 0u; lt < T_sub; ++lt) {
                const uint32_t t = t0 + lt;
                const uint16_t *qb_t = (const uint16_t *)(TT_DS41_L1_VER_Q_BUF_ADDR + t * 512u);
                uint16_t *tile = (uint16_t *)(TT_DS41_L1_GEN_SCRATCH_ADDR + lt * 512u);
                for (uint32_t row = 0u; row < TT_DS41_HEADS_CHIP; ++row) {
                    const uint16_t *src = qb_t + row * 16u;
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        tile[(i >> 1) * 32u + (i & 1u) * 16u + row] = src[i];
                    }
                }
                FENCE_L1();
                noc_write_async(g_cfg.root_noc0, q_base + lt * 16384u + hh * 512u,
                                TT_DS41_L1_GEN_SCRATCH_ADDR + lt * 512u, 512u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            round_contribute(0u, 0u, 0u, hh, seq);
            wait_round(seq);
        } else if (root) {
            round_collect(32u, seq);
            mcast_all_src_dst(q_base, q_base, q_bytes);
            round_release(seq);
        } else {
            wait_round(seq);
        }

        // 4a (Phase S3-B): KV-shared FPU QK up to n_kc <= 128 (2 passes on helpers 0..15 when n_kc > 112 -> VER_V_CACHE + pass*8192)
        const uint32_t act_4a = (n_kc < g_cfg.num_helpers) ? n_kc : g_cfg.num_helpers;
        ++g_round;
        seq = g_round;
        if (helper && g_cfg.helper_idx < act_4a) {
            const uint32_t nh = g_cfg.num_helpers;
            for (uint32_t pass = 0u; g_cfg.helper_idx + pass * nh < n_kc; ++pass) {
                const uint32_t hh = g_cfg.helper_idx + pass * nh, r0 = hh * 8u;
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
                const uint32_t kKx = TT_DS41_L1_VER_V_CACHE_ADDR + pass * 8192u; // 8 KB: [32 sl32][8 j][16 BF16] — reused by 4c!
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t *src = (const uint32_t *)(TT_DS41_L1_W_STAGE_ADDR + j * 1024u);
                    uint32_t *dst = (uint32_t *)(kKx + j * 32u);
                    if (j < cn) {
                        for (uint32_t kt = 0u; kt < 32u; ++kt) {
                            const uint32_t v0 = src[0], v1 = src[1], v2 = src[2], v3 = src[3];
                            const uint32_t v4 = src[4], v5 = src[5], v6 = src[6], v7 = src[7];
                            dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
                            dst[4] = v4; dst[5] = v5; dst[6] = v6; dst[7] = v7;
                            src += 8;
                            dst += 64;
                        }
                    } else {
                        for (uint32_t kt = 0u; kt < 32u; ++kt) {
                            dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
                            dst[4] = 0u; dst[5] = 0u; dst[6] = 0u; dst[7] = 0u;
                            dst += 64;
                        }
                    }
                }
                FENCE_L1();
                wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                mvmul_setup(TT_Q38_WFMT_BF16, 32u, kKx, true, false);
                for (uint32_t lt = 0u; lt < T_sub; ++lt) {
                    const uint32_t out_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + lt * 512u;
                    mvmul_strip_groups<true>(q_base + lt * 16384u, kKx, 32u * 256u, out_l1, 512u, 32u,
                                             TT_Q38_WFMT_BF16, cn);
                    noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + sc_base + lt * sc_stride + hh * 512u, out_l1, 512u,
                                    ID_SYNC);
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
            round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
            wait_round(seq);
        } else if (root) {
            round_collect(act_4a, seq);
            mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR + sc_base, TT_BM_L1_SUB_BUF_ADDR + sc_base, T_sub * sc_stride);
            round_release(seq);
        } else {
            wait_round(seq);
        }

        // 4b (Phase S1.5/S3): min(16 * T_sub, nh) parallel helpers read scores from OWN local SUB_BUF[sc_base..],
        //    run 32-lane SFPU exp(sv - m) -> BF16, and write P directly to ROOT's SUB_BUF[0..p_b] (ZERO overlap!)
        const uint32_t n_4b = TT_DS41_HEADS_CHIP * T_sub;
        const uint32_t act_4b = (n_4b < g_cfg.num_helpers) ? n_4b : g_cfg.num_helpers;
        ++g_round;
        seq = g_round;
        if (helper && g_cfg.helper_idx < act_4b) {
            const uint32_t nh = g_cfg.num_helpers;
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            sfpu_setup_f32(true);
            for (uint32_t h_idx = g_cfg.helper_idx; h_idx < n_4b; h_idx += nh) {
                const uint32_t lt = h_idx >> 4, hh = h_idx & 15u;
                const uint32_t pos_t = ds41_ver_pos(v, t0 + lt);
                const uint32_t w_start_t = (pos_t + 1u > TT_DS41_WINDOW) ? (pos_t + 1u - TT_DS41_WINDOW) : 0u;
                const uint32_t lo_w = w_start_t - w_start_0;
                const uint32_t hi_w = (pos_t + 1u) - w_start_0;
                const float *sc_all = (const float *)(TT_BM_L1_SUB_BUF_ADDR + sc_base + lt * sc_stride) + hh;
                const float sink = misc[TT_DS41_ATT_MISC_SINK + c * TT_DS41_HEADS_CHIP + hh];
                float *sv = (float *)TT_DS41_L1_W_STAGE_ADDR;
                float m = sink;
                for (uint32_t r = lo_w; r < hi_w; ++r) {
                    const float vv = sc_all[r * 16u] * kScale;
                    sv[r] = vv;
                    m = vv > m ? vv : m;
                }
                const uint8_t lt_bit = uint8_t(1u << lt);
                for (uint32_t u = 0u; u < nu_ckv; ++u) {
                    if (u_mask[u] & lt_bit) {
                        const uint32_t r = nw_all + u;
                        const float vv = sc_all[r * 16u] * kScale;
                        sv[r] = vv;
                        m = vv > m ? vv : m;
                    }
                }
                for (uint32_t r = 0u; r < lo_w; ++r) sv[r] = -100.0f;
                for (uint32_t r = lo_w; r < hi_w; ++r) sv[r] = sv[r] - m;
                for (uint32_t r = hi_w; r < nw_all; ++r) sv[r] = -100.0f;
                for (uint32_t u = 0u; u < nu_ckv; ++u) {
                    const uint32_t r = nw_all + u;
                    sv[r] = (u_mask[u] & lt_bit) ? (sv[r] - m) : -100.0f;
                }
                const uint32_t n_pad = n_pv_blk * 128u;
                for (uint32_t r = n_tot; r < n_pad; ++r) sv[r] = -100.0f;
                FENCE_L1();
                constexpr uint32_t kPout = TT_DS41_L1_W_STAGE_ADDR + 0x2000u;
                const uint32_t n_blk = n_pv_blk * 2u;                         // 64 floats/block (<= 14 blocks <= 56 Dst rows!)
                sfpu_unpack_f32_pipelined(TT_DS41_L1_W_STAGE_ADDR, n_blk, 0u, false);
                TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
                for (uint32_t b = 0u; b < n_blk; ++b) {
                    for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                        const uint32_t dr = b * 4u + eo;
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
                        sfpu_exp_neg_lreg0();
                        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
                    }
                }
                sfpu_pack_blocks(0u, n_blk, kPout);
                FENCE_L1();
                const uint16_t *pr = (const uint16_t *)kPout;
                float den = q38_expf(sink - m);
                for (uint32_t r = lo_w; r < hi_w; ++r) {
                    den = den + q38_bf16_to_f32(pr[r]);
                }
                for (uint32_t u = 0u; u < nu_ckv; ++u) {
                    if (u_mask[u] & lt_bit) {
                        den = den + q38_bf16_to_f32(pr[nw_all + u]);
                    }
                }
                *(float *)(kPout + n_pv_blk * 256u) = q38_recipf(den);
                FENCE_L1();
                noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + (lt * TT_DS41_HEADS_CHIP + hh) * p_row_bytes,
                                kPout, p_row_bytes, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
            round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
            wait_round(seq);
        } else if (root) {
            round_collect(act_4b, seq);
            mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_SUB_BUF_ADDR, p_bytes);
            round_release(seq);
        } else {
            wait_round(seq);
        }

        // 4c (Phase S3-B): up to 16 * n_pv_blk <= 128 tasks (helpers 0..15 run pass 1 -> VER_PV_OUT + 16384 when n_pv_blk == 8)
        const uint32_t n_4c = 16u * n_pv_blk;
        const uint32_t act_4c = (n_4c < g_cfg.num_helpers) ? n_4c : g_cfg.num_helpers;
        ++g_round;
        seq = g_round;
        if (helper && g_cfg.helper_idx < act_4c) {
            const uint32_t nh = g_cfg.num_helpers, my_h = g_cfg.helper_idx;
            constexpr uint32_t kVt = TT_DS41_L1_W_STAGE_ADDR + 0x4000u;   // 8 KB: 2 BF16 strips [16][128]
            constexpr uint32_t kPx = TT_DS41_L1_W_STAGE_ADDR + 0x8000u;   // 4 KB: [2][8][8][16] BF16
            for (uint32_t pass = 0u; my_h + pass * nh < n_4c; ++pass) {
                const uint32_t hh = my_h + pass * nh, sl16 = hh / n_pv_blk, blk = hh % n_pv_blk;
                const uint32_t r0 = blk * 128u;
                const uint32_t v_off0 = (sl16 * 2u) * 256u;
                const uint32_t v_off1 = (sl16 * 2u + 1u) * 256u;
                for (uint32_t g = 0u; g < 16u; ++g) {
                    const uint32_t src_h = blk * 16u + g;
                    if (src_h < n_kc) {
                        const uint32_t sh = (src_h >= nh) ? (src_h - nh) : src_h;
                        const uint32_t sp_off = (src_h >= nh) ? 8192u : 0u;
                        if (sh == my_h) {
                            const uint32_t *s0 = (const uint32_t *)(TT_DS41_L1_VER_V_CACHE_ADDR + sp_off + v_off0);
                            const uint32_t *s1 = (const uint32_t *)(TT_DS41_L1_VER_V_CACHE_ADDR + sp_off + v_off1);
                            uint32_t *d0 = (uint32_t *)(kVt + g * 256u);
                            uint32_t *d1 = (uint32_t *)(kVt + 4096u + g * 256u);
                            for (uint32_t w = 0u; w < 64u; ++w) {
                                d0[w] = s0[w];
                                d1[w] = s1[w];
                            }
                        } else {
                            const uint32_t sc = g_cfg.helper_coords[sh];
                            noc_read_async(sc, TT_DS41_L1_VER_V_CACHE_ADDR + sp_off + v_off0, kVt + g * 256u, 256u, ID_SYNC);
                            noc_read_async(sc, TT_DS41_L1_VER_V_CACHE_ADDR + sp_off + v_off1, kVt + 4096u + g * 256u, 256u, ID_SYNC);
                        }
                    } else {
                        uint32_t *d0 = (uint32_t *)(kVt + g * 256u);
                        uint32_t *d1 = (uint32_t *)(kVt + 4096u + g * 256u);
                        for (uint32_t w = 0u; w < 64u; ++w) {
                            d0[w] = 0u;
                            d1[w] = 0u;
                        }
                    }
                }
                wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                mvmul_setup(TT_Q38_WFMT_BF16, 8u, kPx, true, false);
                uint16_t *px = (uint16_t *)kPx;
                noc_wait_id(NOC0_BASE, ID_SYNC);
                FENCE_L1();
                for (uint32_t lt = 0u; lt < T_sub; ++lt) {
                    for (uint32_t hd = 0u; hd < TT_DS41_HEADS_CHIP; ++hd) {
                        const uint32_t *pr = (const uint32_t *)((const uint16_t *)(TT_BM_L1_SUB_BUF_ADDR +
                                                                                   (lt * TT_DS41_HEADS_CHIP + hd) * p_row_bytes) + r0);
                        uint32_t *dp = (uint32_t *)(px + (((hd >> 3) * 8u) * 8u + (hd & 7u)) * 16u);
                        for (uint32_t kt = 0u; kt < 8u; ++kt) {
                            const uint32_t v0 = pr[0], v1 = pr[1], v2 = pr[2], v3 = pr[3];
                            const uint32_t v4 = pr[4], v5 = pr[5], v6 = pr[6], v7 = pr[7];
                            dp[0] = v0; dp[1] = v1; dp[2] = v2; dp[3] = v3;
                            dp[4] = v4; dp[5] = v5; dp[6] = v6; dp[7] = v7;
                            pr += 8;
                            dp += 64;
                        }
                    }
                    FENCE_L1();
                    const uint32_t out_l1 = TT_DS41_L1_VER_PV_OUT_ADDR + pass * 16384u + lt * 2048u;
                    for (uint32_t di = 0u; di < 2u; ++di) {
                        mvmul_strip_groups<true>(kVt + di * 4096u, kPx, 8u * 256u, out_l1 + di * 1024u, 512u, 8u, TT_Q38_WFMT_BF16,
                                                 TT_DS41_HEADS_CHIP);
                    }
                }
            }
            FENCE_L1();
            round_contribute(0u, 0u, 0u, my_h, seq);
            wait_round(seq);
        } else if (root) {
            round_collect(act_4c, seq);
            round_release(seq);
        } else {
            wait_round(seq);
        }
        ds41_prof(DS41_PD_A4);

        // 4d (Phase S3-B): 64 helpers run 32-lane SFPU block sum + * rden -> BF16 (ZERO soft-float for 87.5% of helpers!)
        ++g_round;
        seq = g_round;
        if (helper && g_cfg.helper_idx < 64u) {
            const uint32_t nh = g_cfg.num_helpers;
            const uint32_t hh = g_cfg.helper_idx, d32 = hh >> 1, grp = hh & 1u;
            const uint32_t sl16 = d32 >> 1, di = d32 & 1u;
            for (uint32_t lt = 0u; lt < T_sub; ++lt) {
                for (uint32_t blk = 0u; blk < n_pv_blk; ++blk) {
                    const uint32_t src_h = sl16 * n_pv_blk + blk;
                    const uint32_t sh = (src_h >= nh) ? (src_h - nh) : src_h;
                    const uint32_t sp_off = (src_h >= nh) ? 16384u : 0u;
                    const uint32_t src_addr = TT_DS41_L1_VER_PV_OUT_ADDR + sp_off + lt * 2048u + di * 1024u + grp * 512u;
                    const uint32_t dst_addr = TT_DS41_L1_W_STAGE_ADDR + (lt * n_pv_blk + blk) * 512u;
                    if (sh == hh) {
                        const uint32_t *sp = (const uint32_t *)src_addr;
                        uint32_t *dp = (uint32_t *)dst_addr;
                        for (uint32_t w = 0u; w < 128u; ++w) {
                            dp[w] = sp[w];
                        }
                    } else {
                        noc_read_async(g_cfg.helper_coords[sh], src_addr, dst_addr, 512u, ID_SYNC);
                    }
                }
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            uint16_t *ob_buf = (uint16_t *)(TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE);
            const bool last_sub = (t0 + T_sub == T);
            const uint32_t send_rows = last_sub ? (8u - t0) : T_sub;
            const bool do_rope = (d32 >= 28u);
            constexpr uint32_t kRdenBuf = TT_DS41_L1_W_STAGE_ADDR + 0x10000u; // 512 B (2 blocks)
            constexpr uint32_t kPackTmp = TT_DS41_L1_W_STAGE_ADDR + 0x11000u; // 512 B F32 or 256 B BF16
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            sfpu_setup_f32(!do_rope);
            for (uint32_t lt = 0u; lt < T_sub; ++lt) {
                uint32_t *rv = (uint32_t *)kRdenBuf;
                for (uint32_t lhd = 0u; lhd < 8u; ++lhd) {
                    const uint32_t hd = grp * 8u + lhd;
                    const uint32_t ru = *(const uint32_t *)(TT_BM_L1_SUB_BUF_ADDR + (lt * TT_DS41_HEADS_CHIP + hd) * p_row_bytes +
                                                            n_pv_blk * 256u);
                    for (uint32_t e = 0u; e < 16u; ++e) rv[lhd * 16u + e] = ru;
                }
                FENCE_L1();
                sfpu_unpack_f32_pipelined(TT_DS41_L1_W_STAGE_ADDR + lt * n_pv_blk * 512u, n_pv_blk * 2u, 0u, false);
                sfpu_unpack_f32_pipelined(kRdenBuf, 2u, 64u, true);
                TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                        const uint32_t r0 = sub * 4u + eo;
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r0));
                        for (uint32_t blk = 1u; blk < n_pv_blk; ++blk) {
                            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, blk * 8u + r0));
                            TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
                        }
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 64u + r0));
                        TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r0));
                    }
                }
                sfpu_pack_blocks(0u, 2u, kPackTmp);
                FENCE_L1();
                if (!do_rope) {
                    const uint32_t *sb = (const uint32_t *)kPackTmp;
                    for (uint32_t lhd = 0u; lhd < 8u; ++lhd) {
                        uint32_t *db = (uint32_t *)(ob_buf + (lhd * send_rows + lt) * 16u);
                        for (uint32_t w = 0u; w < 8u; ++w) db[w] = sb[lhd * 8u + w];
                    }
                } else {
                    const float *sf = (const float *)kPackTmp;
                    const float *cst = ds41_ver_rope(t0 + lt, compressed ? 1u : 0u) + (d32 - 28u) * 16u;
                    for (uint32_t lhd = 0u; lhd < 8u; ++lhd) {
                        const float *ov = sf + lhd * 16u;
                        uint16_t *ob = ob_buf + (lhd * send_rows + lt) * 16u;
                        for (uint32_t i = 0u; i < 8u; ++i) {
                            const float a0 = ov[2u * i], b0 = ov[2u * i + 1u];
                            const float cc = cst[2u * i], ss = -cst[2u * i + 1u];
                            ob[2u * i] = q38_f32_to_bf16(a0 * cc - b0 * ss);
                            ob[2u * i + 1u] = q38_f32_to_bf16(a0 * ss + b0 * cc);
                        }
                    }
                }
            }
            if (last_sub) {
                for (uint32_t lhd = 0u; lhd < 8u; ++lhd) {
                    for (uint32_t lt = T_sub; lt < send_rows; ++lt) {
                        uint32_t *z = (uint32_t *)(ob_buf + (lhd * send_rows + lt) * 16u);
                        for (uint32_t w = 0u; w < 8u; ++w) z[w] = 0u;
                    }
                }
            }
            FENCE_L1();
            for (uint32_t lhd = 0u; lhd < 8u; ++lhd) {
                const uint32_t kt = lhd * 32u + d32;
                noc_write_async(g_cfg.root_noc0, TT_BM_L1_X_ACT_ADDR + grp * 65536u + (kt * 8u + t0) * 32u,
                                TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE + lhd * send_rows * 32u, send_rows * 32u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            round_contribute(0u, 0u, 0u, hh, seq);
            wait_round(seq);
        } else if (root) {
            round_collect(64u, seq);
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

// Unique resident expert entry across T <= 8 tokens (24 B; max 48 entries -> 1,152 B + 16 B count in VER_UNIQ_ADDR).
struct Ds41VerUniqRes {
    uint16_t id;
    uint16_t slot;
    uint8_t cnt;
    uint8_t pad[3];
    uint8_t tok[TT_DS41_MAX_VER];
    uint8_t pick[TT_DS41_MAX_VER];
};
static_assert(sizeof(Ds41VerUniqRes) == 24u);

// Multi-row MoE sub-block (T = 1..8):
//   - M1: 1-pass batched router (24) + shgu (72) across all T tokens.
//   - M2: Root routes T tokens, builds ascending unique resident expert table, releases M3 early, ships batched CPU lane mailbox.
//   - M3: Union resident w1/w3 (Hot BFP4 + Warm SFPU-IQ LoFi) + shared SwiGLU -> h_ag[4][T][8192 B].
//   - M4: 1-shot all-gather of h_ag across 4 chips.
//   - M5: M5a 112-helper Warm SFPU-IQ LoFi -> Root SUB_BUF+0x28000; M5b 80-helper Hot+Shared+Warm sum -> y_ag[0..0x28000].
[[gnu::noinline, gnu::optimize("Os")]] static void ds41_ver_moe_layer(const Ds41MoeDesc &m, const float *bias, const Ds41VerifyDesc &v, uint32_t lane_rec,
                                                 uint32_t lane_tag, uint32_t layer, uint64_t lane_host) {
    const bool helper = !g_cfg.is_lead;
    const bool root = g_cfg.core_idx == 0u;
    const uint32_t c = g_cfg.chip_idx, T = v.T;
    constexpr uint32_t kRtr = TT_DS41_EXPERTS / 16u;                      // 24
    constexpr uint32_t kShGu = TT_DS41_MOE_GU_STRIPS;                     // 72
    constexpr uint32_t kHalf = kShGu / 2u;                                // 36
    // Helpers read local h_ag (0x18000..0x58000); Root receives M5a Warm partials at 0x28000..0x44000 and M5b y_ag at 0x00000..0x28000!
    constexpr uint32_t kHAgBase = TT_BM_L1_SUB_BUF_ADDR + 0x18000u;       // [4 chips][T][8192 B] <= 256 KB (0x18000..0x58000)
    static_assert(TT_DS41_CHIPS * TT_DS41_MAX_VER * TT_DS41_DIM_CHIP * 4u <= 0x28000u);
    static_assert(0x18000u + TT_DS41_CHIPS * TT_DS41_MAX_VER * 8192u <= 0x58000u);

    // M1: batched router (with sqrt(softplus)) + shgu (rows = T) -> strip-major SUB_BUF [96][T][16] F32 (<= 36.9 KB)
    const bool early_x_pcie = root && (lane_host != 0ull) && (c == 0u);
    ++g_round;
    uint32_t seq = g_round;
    if (helper) {
        const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
        const uint32_t k_tiles = TT_DS41_DIM / 16u;
        const uint32_t x_gstride = k_tiles * 256u;
        uint32_t cur_fmt = 0xFFFFFFFFu, wr_infl = 0u, i = 0u;
        for (uint32_t j = h; j < kRtr + kShGu; j += nh, ++i) {
            const uint32_t wfmt = (j < kRtr) ? TT_Q38_WFMT_BF16 : TT_Q38_WFMT_BFP8;
            const uint32_t s = (j < kRtr) ? j : (j - kRtr);
            const uint32_t dram = (j < kRtr) ? m.rtr_dram : m.shgu_dram;
            const uint32_t sb = (j < kRtr) ? m.rtr_sb : m.shgu_sb;
            noc_read_async(g_cfg.dram_coord[s & 7u], dram + (s >> 3) * sb, TT_DS41_L1_W_STAGE_ADDR, sb, 0u);
            if (wfmt != cur_fmt) {
                wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                mvmul_setup(wfmt, k_tiles, TT_BM_L1_X_ACT_ADDR, true, false);
                cur_fmt = wfmt;
            }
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
        // Overlap slot_dram read AND Chip 0's 80 KB PCIe X_ACT upload with M1!
        noc_read_async(g_cfg.dram_coord[0], m.slot_dram, TT_DS41_L1_ROOT_VEC_ADDR, TT_DS41_EXPERTS * 2u, ID_PREFETCH);
        if (early_x_pcie) {
            ds41_lane_pcie_write(lane_host + 1024ull, TT_BM_L1_X_ACT_ADDR, (TT_DS41_DIM / 16u) * 256u);
        }
        round_collect(g_cfg.num_helpers, seq);
        ds41_prof(DS41_PD_M1);
        mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_SUB_BUF_ADDR, kRtr * T * 64u);
        round_release(seq);
    } else {
        wait_round(seq);
    }
    // M2 (Phase S3): T parallel helpers run ds41_route_from_scores -> Root fills slots, builds uarr, releases M3 early!
    ++g_round;
    seq = g_round;
    if (helper && g_cfg.helper_idx < T) {
        const uint32_t t = g_cfg.helper_idx;
        const float *m1 = (const float *)TT_BM_L1_SUB_BUF_ADDR;
        float sc_t[TT_DS41_EXPERTS];
        for (uint32_t j = 0u; j < kRtr; ++j) {
            const float *sr = m1 + (j * T + t) * 16u;
            float *dr = sc_t + j * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) {
                dr[l] = sr[l];
            }
        }
        auto &pk = *(Ds41MoePicks *)TT_DS41_L1_GEN_SCRATCH_ADDR;
        ds41_route_from_scores(sc_t, bias, pk.ids, pk.wts);
        for (uint32_t j = 0u; j < 13u; ++j) {
            pk.pad[j] = 0u;
        }
        FENCE_L1();
        round_contribute(TT_DS41_L1_GEN_SCRATCH_ADDR, TT_DS41_L1_VER_PICKS_SRC_ADDR + t * 128u, 128u, t, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(T, seq);
        noc_wait_id(NOC0_BASE, ID_PREFETCH);
        const uint16_t *tab = (const uint16_t *)TT_DS41_L1_ROOT_VEC_ADDR;
        auto *pks = (Ds41MoePicks *)TT_DS41_L1_VER_PICKS_SRC_ADDR;
        uint32_t total_miss = 0u;
        for (uint32_t t = 0u; t < T; ++t) {
            pks[t].n_miss = 0u;
            for (uint32_t q = 0u; q < TT_DS41_TOP_K; ++q) {
                pks[t].slots[q] = tab[pks[t].ids[q]];
                pks[t].n_miss += (pks[t].slots[q] & TT_DS41_SLOT_MISS) ? 1u : 0u;
            }
            total_miss += pks[t].n_miss;
        }
        uint32_t *ucnt_p = (uint32_t *)TT_DS41_L1_VER_UNIQ_ADDR;
        auto *uarr = (Ds41VerUniqRes *)(TT_DS41_L1_VER_UNIQ_ADDR + 16u);
        uint32_t nu = 0u, nu_hot = 0u;
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t q = 0u; q < TT_DS41_TOP_K; ++q) {
                if (pks[t].slots[q] & TT_DS41_SLOT_MISS) {
                    continue;
                }
                const uint16_t id = uint16_t(pks[t].ids[q]);
                const uint16_t sl = uint16_t(pks[t].slots[q]);
                // Phase S2: partition uarr into [Hot BFP4 (ascending id) | Warm SFPU-IQ (ascending id)]!
                const uint32_t key = ((sl & TT_DS41_SLOT_WARM) ? 0x10000u : 0u) | uint32_t(id);
                uint32_t pos = 0u;
                while (pos < nu && ((((uarr[pos].slot & TT_DS41_SLOT_WARM) ? 0x10000u : 0u) | uint32_t(uarr[pos].id)) < key)) {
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
                    if (!(sl & TT_DS41_SLOT_WARM)) {
                        ++nu_hot;
                    }
                }
            }
        }
        ucnt_p[0] = nu;
        ucnt_p[1] = total_miss;
        ucnt_p[2] = nu_hot;
        mcast_all_src_dst(TT_DS41_L1_VER_PICKS_SRC_ADDR, TT_DS41_L1_VER_PICKS_ADDR, T * 128u);
        mcast_all_src_dst(TT_DS41_L1_VER_UNIQ_ADDR, TT_DS41_L1_VER_UNIQ_ADDR, 16u + nu * sizeof(Ds41VerUniqRes));
        ds41_prof(DS41_PD_M2);
        round_release(seq);
        // Phase S3: All 112 helpers start M3 immediately while Root finishes PCIe mailbox fence + doorbell in parallel!
        if ((lane_host != 0ull || lane_rec != 0u) && total_miss != 0u && c == 0u) {
            uint32_t *hdr = (uint32_t *)(TT_DS41_L1_ROOT_VEC_ADDR + 1024u);
            hdr[0] = lane_tag | 0x80000000u;                              // bit 31 = batched verify mailbox record
            hdr[1] = layer;
            hdr[2] = T;
            hdr[3] = total_miss;
            for (uint32_t i = 4u; i < 16u; ++i) {
                hdr[i] = 0u;
            }
            uint32_t *pk_out = (uint32_t *)(TT_DS41_L1_ROOT_VEC_ADDR + 1088u);  // T x 64 B picks (<= 512 B -> ends at 1600)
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
                noc_wait_id(NOC0_BASE, ID_SYNC);
                noc_read_pcie_async(lane_host, TT_DS41_L1_ROOT_VEC_ADDR + 2048u, 64u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                ds41_lane_pcie_write(lane_host, TT_DS41_L1_ROOT_VEC_ADDR + 1024u, 64u);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            } else {
                noc_write_async(g_cfg.dram_coord[0], lane_rec + 64u, TT_DS41_L1_ROOT_VEC_ADDR + 1088u, T * 64u, ID_SYNC);
                noc_write_async(g_cfg.dram_coord[0], lane_rec + 1024u, TT_BM_L1_X_ACT_ADDR, (TT_DS41_DIM / 16u) * 256u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                noc_write_async(g_cfg.dram_coord[0], lane_rec, TT_DS41_L1_ROOT_VEC_ADDR + 1024u, 64u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
        } else if (early_x_pcie) {
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
    } else {
        wait_round(seq);
    }
    const auto *pks = (const Ds41MoePicks *)TT_DS41_L1_VER_PICKS_ADDR;
    const uint32_t nu = ((const uint32_t *)TT_DS41_L1_VER_UNIQ_ADDR)[0];
    const uint32_t total_miss = ((const uint32_t *)TT_DS41_L1_VER_UNIQ_ADDR)[1];
    const uint32_t nu_hot = ((const uint32_t *)TT_DS41_L1_VER_UNIQ_ADDR)[2];
    const uint32_t nu_warm = nu - nu_hot;
    const auto *uarr = (const Ds41VerUniqRes *)(TT_DS41_L1_VER_UNIQ_ADDR + 16u);
    const Ds41WarmDesc wd = *(const Ds41WarmDesc *)((const uint32_t *)TT_DS41_L1_ATT_MISC_ADDR + TT_DS41_MOE_MISC_WARM);

    // M3: Double-buffered Hot BFP4 (nu_hot * 36) + Warm SFPU-IQ (nu_warm * 36) + shared SwiGLU (36) across 112 helpers -> h_ag
    ++g_round;
    seq = g_round;
    if (helper) {
        const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
        const uint32_t k_tiles = TT_DS41_DIM / 16u, x_gstride = k_tiles * 256u;
        const uint32_t hot_tasks = nu_hot * kHalf;
        const uint32_t hot_cnt = (hot_tasks > h) ? ((hot_tasks - 1u - h) / nh + 1u) : 0u;
        if (hot_cnt > 0u) {
            for (uint32_t i = 0u; i < 2u && i < hot_cnt; ++i) {
                const uint32_t task = h + i * nh;
                const uint32_t u = task / kHalf, st = task % kHalf;
                const uint32_t sx0 = st, sx1 = st + kHalf;
                const uint32_t base = TT_DS41_L1_W_STAGE_ADDR + (i & 1u) * TT_DS41_W_SLOT_STRIDE;
                const uint32_t sl = uint32_t(uarr[u].slot) & TT_DS41_SLOT_MASK;
                noc_read_async(g_cfg.dram_coord[sx0 & 7u], m.gu_dram + (sl * 9u + (sx0 >> 3)) * m.gu_sb, base, m.gu_sb, i & 1u);
                noc_read_async(g_cfg.dram_coord[sx1 & 7u], m.gu_dram + (sl * 9u + (sx1 >> 3)) * m.gu_sb, base + m.gu_sb, m.gu_sb,
                               i & 1u);
            }
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(TT_Q38_WFMT_BFP4, k_tiles, TT_BM_L1_X_ACT_ADDR, true, false);
            for (uint32_t i = 0u; i < hot_cnt; ++i) {
                const uint32_t task = h + i * nh, slot = i & 1u;
                const uint32_t u = task / kHalf, st = task % kHalf;
                const Ds41VerUniqRes &ur = uarr[u];
                const uint32_t base = TT_DS41_L1_W_STAGE_ADDR + slot * TT_DS41_W_SLOT_STRIDE;
                noc_wait_id(NOC0_BASE, slot);
                uint32_t nc0 = 0u, na0 = 0u, nb0 = 0u, nc1 = 0u, na1 = 0u, nb1 = 0u;
                if (i + 2u < hot_cnt) {
                    const uint32_t nt = h + (i + 2u) * nh;
                    const uint32_t nu2 = nt / kHalf, nst = nt % kHalf;
                    const uint32_t nsx0 = nst, nsx1 = nst + kHalf, nsl = uint32_t(uarr[nu2].slot) & TT_DS41_SLOT_MASK;
                    nc0 = g_cfg.dram_coord[nsx0 & 7u];
                    na0 = m.gu_dram + (nsl * 9u + (nsx0 >> 3)) * m.gu_sb;
                    nb0 = m.gu_sb;
                    nc1 = g_cfg.dram_coord[nsx1 & 7u];
                    na1 = m.gu_dram + (nsl * 9u + (nsx1 >> 3)) * m.gu_sb;
                    nb1 = m.gu_sb;
                }
                mvmul_strip_groups<false>(base, TT_BM_L1_X_ACT_ADDR, x_gstride, TT_DS41_L1_GEN_SCRATCH_ADDR, 512u, k_tiles,
                                          TT_Q38_WFMT_BFP4, T, nc0, na0, nb0, slot);
                mvmul_strip_groups<false>(base + m.gu_sb, TT_BM_L1_X_ACT_ADDR, x_gstride, TT_DS41_L1_GEN_SCRATCH_ADDR + 512u, 512u,
                                          k_tiles, TT_Q38_WFMT_BFP4, T, nc1, na1, nb1, slot);
                const float *gg = (const float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
                const float *uu = (const float *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 512u);
                const uint32_t hb_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + 1024u + (i & 3u) * 256u;
                if ((i & 3u) == 0u && i > 0u) {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                }
                uint16_t *hb = (uint16_t *)hb_l1;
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
                                    hb_l1 + k * 32u, 32u, ID_SYNC);
                }
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        // Phase S2: Warm SFPU-IQ w1/w3 (rotate start helper past hot_tasks % nh so helper 0 doesn't take double remainder!)
        const uint32_t warm_tasks = nu_warm * kHalf;
        const uint32_t hw = (h + nh - (hot_tasks % nh)) % nh;
        const uint32_t warm_cnt = (warm_tasks > hw) ? ((warm_tasks - 1u - hw) / nh + 1u) : 0u;
        if (warm_cnt > 0u) {
            const uint32_t in_slot[2] = {TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE,
                                         TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE + 0x14000u};
            const uint32_t bf16_out = TT_DS41_L1_W_STAGE_ADDR;
            for (uint32_t i = 0u; i < 2u && i < warm_cnt; ++i) {
                const uint32_t task = hw + i * nh;
                const uint32_t u = nu_hot + task / kHalf, st = task % kHalf;
                const uint32_t sx0 = st, sx1 = st + kHalf;
                const uint32_t wsl = uint32_t(uarr[u].slot) & TT_DS41_SLOT_MASK;
                noc_read_async(g_cfg.dram_coord[sx0 & 7u], wd.wgu_dram + (wsl * 9u + (sx0 >> 3)) * wd.wgu_sb, in_slot[i & 1u],
                               wd.wgu_sb, i & 1u);
                noc_read_async(g_cfg.dram_coord[sx1 & 7u], wd.wgu_dram + (wsl * 9u + (sx1 >> 3)) * wd.wgu_sb,
                               in_slot[i & 1u] + wd.wgu_sb, wd.wgu_sb, i & 1u);
            }
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            ds41_siq_prepare(wd.gu_fmt, true);
            for (uint32_t i = 0u; i < warm_cnt; ++i) {
                const uint32_t task = hw + i * nh, slot = i & 1u;
                const uint32_t u = nu_hot + task / kHalf, st = task % kHalf;
                const Ds41VerUniqRes &ur = uarr[u];
                const uint32_t in_b = in_slot[slot];
                noc_wait_id(NOC0_BASE, slot);
                // Gate strip unpack -> BF16 HiFi2 FPU (rel_y = 0.0041, only +0.2 ms vs LoFi!)
                sfpu_setup_f32(true);
                ds41_siq_unpack_strip(wd.gu_fmt, in_b, bf16_out, TT_DS41_DIM);
                mvmul_setup(TT_Q38_WFMT_BF16, k_tiles, TT_BM_L1_X_ACT_ADDR, true, false);
                mvmul_strip_hifi2(bf16_out, TT_DS41_L1_GEN_SCRATCH_ADDR, k_tiles, TT_Q38_WFMT_BF16, false);
                // Up strip unpack -> prefetch next pair into in_b -> BF16 HiFi2 FPU
                sfpu_setup_f32(true);
                ds41_siq_unpack_strip(wd.gu_fmt, in_b + wd.wgu_sb, bf16_out, TT_DS41_DIM);
                if (i + 2u < warm_cnt) {
                    const uint32_t nt = hw + (i + 2u) * nh;
                    const uint32_t nu2 = nu_hot + nt / kHalf, nst = nt % kHalf;
                    const uint32_t nsx0 = nst, nsx1 = nst + kHalf, nwsl = uint32_t(uarr[nu2].slot) & TT_DS41_SLOT_MASK;
                    noc_read_async(g_cfg.dram_coord[nsx0 & 7u], wd.wgu_dram + (nwsl * 9u + (nsx0 >> 3)) * wd.wgu_sb, in_b,
                                   wd.wgu_sb, slot);
                    noc_read_async(g_cfg.dram_coord[nsx1 & 7u], wd.wgu_dram + (nwsl * 9u + (nsx1 >> 3)) * wd.wgu_sb,
                                   in_b + wd.wgu_sb, wd.wgu_sb, slot);
                }
                mvmul_setup(TT_Q38_WFMT_BF16, k_tiles, TT_BM_L1_X_ACT_ADDR, true, false);
                mvmul_strip_hifi2(bf16_out, TT_DS41_L1_GEN_SCRATCH_ADDR + 512u, k_tiles, TT_Q38_WFMT_BF16, false);
                const float *gg = (const float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
                const float *uu = (const float *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 512u);
                const uint32_t hb_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + 1024u + (i & 3u) * 256u;
                if ((i & 3u) == 0u && i > 0u) {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                }
                uint16_t *hb = (uint16_t *)hb_l1;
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
                                    hb_l1 + k * 32u, 32u, ID_SYNC);
                }
            }
            ds41_siq_finish();
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        // Shared expert: M1's shgu outputs on root SUB_BUF (load-balanced across nh helpers starting at res_tasks)
        const uint32_t res_tasks = nu * kHalf;
        const uint32_t tot_tasks = res_tasks + kHalf;
        const uint32_t res_cnt = (res_tasks > h) ? ((res_tasks - 1u - h) / nh + 1u) : 0u;
        const uint32_t first_sh = (res_tasks > h) ? (h + res_cnt * nh) : h;
        for (uint32_t task = first_sh; task < tot_tasks; task += nh) {
            const uint32_t st = task - res_tasks;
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

    // M5 (Phase S2-Fast + S1.5):
    //   M5a (when nu_warm > 0): ALL 112 helpers split nu_warm * 80 Warm down strips contiguously (1.40x faster than 80 helpers!),
    //       each touching <= 2 strips and writing <= 2 partials to Root SUB_BUF + 0x28000 + h * 768 (86 KB, fits below 0x58000!).
    //   M5b: 80 helpers run Hot BFP4 + Shared BFP8 + sum their 1..3 Warm partials from Root SUB_BUF + 0x28000 -> y!
    const uint32_t kYStride = T * TT_DS41_DIM_CHIP * 4u;
    constexpr uint32_t kM5WarmBase = TT_BM_L1_SUB_BUF_ADDR + 0x28000u;    // 112 x 1024 B = 114,688 B (0x28000..0x44000 <= 0x58000)
    constexpr uint32_t kKT = TT_DS41_MOE_INTER / 16u;                     // 144
    auto pack_xh_res = [&](uint32_t xh_base, const Ds41VerUniqRes &ur) {
        for (uint32_t k = 0u; k < ur.cnt; ++k) {
            const uint32_t tok = ur.tok[k], pk_i = ur.pick[k];
            for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                const uint32_t *src =
                    (const uint32_t *)(kHAgBase + (cc * T + tok) * 8192u + pk_i * TT_DS41_INTER_CHIP * 2u);
                uint32_t *dst = (uint32_t *)(xh_base + (cc * 36u * 8u + k) * 32u);
                for (uint32_t kt = 0u; kt < 36u; ++kt) {
                    const uint32_t v0 = src[0], v1 = src[1], v2 = src[2], v3 = src[3];
                    const uint32_t v4 = src[4], v5 = src[5], v6 = src[6], v7 = src[7];
                    dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
                    dst[4] = v4; dst[5] = v5; dst[6] = v6; dst[7] = v7;
                    src += 8;
                    dst += 64;
                }
            }
        }
        FENCE_L1();
    };
    auto pack_xh_sh = [&](uint32_t xh_base) {
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                const uint32_t *src =
                    (const uint32_t *)(kHAgBase + (cc * T + t) * 8192u + TT_DS41_TOP_K * TT_DS41_INTER_CHIP * 2u);
                uint32_t *dst = (uint32_t *)(xh_base + (cc * 36u * 8u + t) * 32u);
                for (uint32_t kt = 0u; kt < 36u; ++kt) {
                    const uint32_t v0 = src[0], v1 = src[1], v2 = src[2], v3 = src[3];
                    const uint32_t v4 = src[4], v5 = src[5], v6 = src[6], v7 = src[7];
                    dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
                    dst[4] = v4; dst[5] = v5; dst[6] = v6; dst[7] = v7;
                    src += 8;
                    dst += 64;
                }
            }
        }
        FENCE_L1();
    };

    if (nu_warm > 0u) {
        ++g_round;
        seq = g_round;
        if (helper) {
            const uint32_t hh = g_cfg.helper_idx, nh = g_cfg.num_helpers;
            const uint32_t total_w = nu_warm * 80u;
            const uint32_t k0 = (total_w * hh) / nh, k1 = (total_w * (hh + 1u)) / nh;
            const uint32_t cnt_w = (k1 > k0) ? (k1 - k0) : 0u;
            if (cnt_w > 0u) {
                const uint32_t s0 = k0 / nu_warm, s1 = (k1 - 1u) / nu_warm;
                const uint32_t bf16_out = TT_DS41_L1_W_STAGE_ADDR;
                const uint32_t in_slot[2] = {TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE,
                                             TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE + 0x4000u};
                const uint32_t xh_addr[2] = {TT_DS41_L1_VER_XH_ADDR, TT_DS41_L1_VER_XH1_ADDR};
                const uint32_t out_addr[2] = {TT_DS41_L1_GEN_SCRATCH_ADDR, TT_DS41_L1_GEN_SCRATCH_ADDR + 512u};
                float wacc[2][TT_DS41_MAX_VER][16];
                for (uint32_t p = 0u; p < 2u; ++p)
                    for (uint32_t t = 0u; t < T; ++t)
                        for (uint32_t l = 0u; l < 16u; ++l) wacc[p][t][l] = 0.0f;
                for (uint32_t i = 0u; i < 2u && i < cnt_w; ++i) {
                    const uint32_t tk = k0 + i, ts = tk / nu_warm, wi = tk % nu_warm;
                    const uint32_t wsl = uint32_t(uarr[nu_hot + wi].slot) & TT_DS41_SLOT_MASK;
                    noc_read_async(g_cfg.dram_coord[ts & 7u], wd.wdn_dram + (wsl * 10u + (ts >> 3)) * wd.wdn_sb,
                                   in_slot[i & 1u], wd.wdn_sb, i & 1u);
                }
                pack_xh_res(xh_addr[0], uarr[nu_hot + (k0 % nu_warm)]);
                wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                ds41_siq_prepare(wd.dn_fmt, true);
                for (uint32_t i = 0u; i < cnt_w; ++i) {
                    const uint32_t slot = i & 1u, nslot = slot ^ 1u;
                    const uint32_t tk = k0 + i, ts = tk / nu_warm, wi = tk % nu_warm;
                    const Ds41VerUniqRes &ur = uarr[nu_hot + wi];
                    noc_wait_id(NOC0_BASE, slot);
                    sfpu_setup_f32(true);
                    ds41_siq_unpack_strip(wd.dn_fmt, in_slot[slot], bf16_out, TT_DS41_MOE_INTER);
                    if (i + 2u < cnt_w) {
                        const uint32_t tk2 = k0 + i + 2u, ts2 = tk2 / nu_warm, wi2 = tk2 % nu_warm;
                        const uint32_t wsl2 = uint32_t(uarr[nu_hot + wi2].slot) & TT_DS41_SLOT_MASK;
                        noc_read_async(g_cfg.dram_coord[ts2 & 7u], wd.wdn_dram + (wsl2 * 10u + (ts2 >> 3)) * wd.wdn_sb,
                                       in_slot[slot], wd.wdn_sb, slot);
                    }
                    mvmul_setup(TT_Q38_WFMT_BF16, kKT, xh_addr[slot], true, false);
                    mvmul_strip_hifi2(bf16_out, out_addr[slot], kKT, TT_Q38_WFMT_BF16, false, 0u, 0u, 0u, 0u, 0u, false);
                    if (i + 1u < cnt_w) {
                        pack_xh_res(xh_addr[nslot], uarr[nu_hot + ((k0 + i + 1u) % nu_warm)]);
                    }
                    wait_tensix(WAIT_PACK);
                    const uint32_t wp = (ts == s0) ? 0u : 1u;
                    const float *o = (const float *)out_addr[slot];
                    for (uint32_t k = 0u; k < ur.cnt; ++k) {
                        const uint32_t tok = ur.tok[k];
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            wacc[wp][tok][l] = wacc[wp][tok][l] + o[k * 16u + l];
                        }
                    }
                }
                ds41_siq_finish();
                float *wb0 = (float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
                for (uint32_t t = 0u; t < T; ++t)
                    for (uint32_t l = 0u; l < 16u; ++l) wb0[t * 16u + l] = wacc[0][t][l];
                if (s1 > s0) {
                    float *wb1 = (float *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 512u);
                    for (uint32_t t = 0u; t < T; ++t)
                        for (uint32_t l = 0u; l < 16u; ++l) wb1[t * 16u + l] = wacc[1][t][l];
                }
                FENCE_L1();
                noc_write_async(g_cfg.root_noc0, kM5WarmBase + hh * 1024u, TT_DS41_L1_GEN_SCRATCH_ADDR,
                                (s1 > s0) ? (512u + T * 64u) : (T * 64u), ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
            round_contribute(0u, 0u, 0u, hh, seq);
            wait_round(seq);
        } else if (root) {
            round_collect(g_cfg.num_helpers, seq);
            round_release(seq);
        } else {
            wait_round(seq);
        }
    }

    ++g_round;
    seq = g_round;
    if (helper && g_cfg.helper_idx < 80u) {
        const uint32_t s = g_cfg.helper_idx;
        const uint32_t dcoord = g_cfg.dram_coord[s & 7u], s_ch = s >> 3;
        const uint32_t st_addr[2] = {TT_DS41_L1_W_STAGE_ADDR, TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE};
        const uint32_t xh_addr[2] = {TT_DS41_L1_VER_XH_ADDR, TT_DS41_L1_VER_XH1_ADDR};
        const uint32_t out_addr[2] = {TT_DS41_L1_GEN_SCRATCH_ADDR, TT_DS41_L1_GEN_SCRATCH_ADDR + 512u};
        float acc[TT_DS41_MAX_VER][16];
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t l = 0u; l < 16u; ++l) {
                acc[t][l] = 0.0f;
            }
        }
        // Kick off Warm partial reads from Root SUB_BUF+0x28000 right away (overlapped with Hot/Shared!)
        uint32_t n_wp = 0u;
        if (nu_warm > 0u) {
            const uint32_t nh = g_cfg.num_helpers, total_w = nu_warm * 80u;
            const uint32_t lo = s * nu_warm, hi = lo + nu_warm;
            uint32_t hh = (lo * nh) / total_w;
            while (hh < nh && ((total_w * (hh + 1u)) / nh) <= lo) ++hh;
            while (hh < nh && ((total_w * hh) / nh) < hi) {
                const uint32_t s0_hh = ((total_w * hh) / nh) / nu_warm;
                const uint32_t sl_off = (s == s0_hh) ? 0u : 512u;
                noc_read_async(g_cfg.root_noc0, kM5WarmBase + hh * 1024u + sl_off,
                               TT_DS41_L1_GEN_SCRATCH_ADDR + 1024u + n_wp * 512u, T * 64u, ID_SYNC);
                ++n_wp;
                ++hh;
            }
        }
        // M5b: Hot BFP4 down strips (u = 0 .. nu_hot - 1)
        if (nu_hot > 0u) {
            const uint32_t sl0 = uint32_t(uarr[0].slot) & TT_DS41_SLOT_MASK;
            noc_read_async(dcoord, m.dn_dram + (sl0 * 10u + s_ch) * m.dn_sb, st_addr[0], m.dn_sb, 0u);
            if (nu_hot > 1u) {
                const uint32_t sl1 = uint32_t(uarr[1].slot) & TT_DS41_SLOT_MASK;
                noc_read_async(dcoord, m.dn_dram + (sl1 * 10u + s_ch) * m.dn_sb, st_addr[1], m.dn_sb, 1u);
            } else {
                noc_read_async(dcoord, m.shdn_dram + s_ch * m.shdn_sb, st_addr[1], m.shdn_sb, 1u);
            }
            pack_xh_res(xh_addr[0], uarr[0]);
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(TT_Q38_WFMT_BFP4, kKT, xh_addr[0], true, false);
            for (uint32_t u = 0u; u < nu_hot; ++u) {
                const uint32_t slot = u & 1u, nslot = slot ^ 1u;
                const Ds41VerUniqRes &ur = uarr[u];
                noc_wait_id(NOC0_BASE, slot);
                if (g_mvmul_cfg.x_addr != xh_addr[slot]) {
                    set_base_pipelined(L1Base::Unpack1, xh_addr[slot]);
                    g_mvmul_cfg.x_addr = xh_addr[slot];
                }
                uint32_t nc = 0u, na = 0u, nb = 0u;
                if (u + 2u < nu_hot) {
                    const uint32_t sl2 = uint32_t(uarr[u + 2u].slot) & TT_DS41_SLOT_MASK;
                    nc = dcoord;
                    na = m.dn_dram + (sl2 * 10u + s_ch) * m.dn_sb;
                    nb = m.dn_sb;
                } else if (u + 2u == nu_hot) {
                    nc = dcoord;
                    na = m.shdn_dram + s_ch * m.shdn_sb;
                    nb = m.shdn_sb;
                }
                mvmul_strip_lofi<false>(st_addr[slot], out_addr[slot], kKT, TT_Q38_WFMT_BFP4, nc, na, nb, slot, 0u, false);
                if (u + 1u < nu_hot) {
                    pack_xh_res(xh_addr[nslot], uarr[u + 1u]);
                } else {
                    pack_xh_sh(xh_addr[nslot]);
                }
                wait_tensix(WAIT_PACK);
                const float *o = (const float *)out_addr[slot];
                for (uint32_t k = 0u; k < ur.cnt; ++k) {
                    const uint32_t tok = ur.tok[k];
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        acc[tok][l] = acc[tok][l] + o[k * 16u + l];
                    }
                }
            }
        } else {
            noc_read_async(dcoord, m.shdn_dram + s_ch * m.shdn_sb, st_addr[0], m.shdn_sb, 0u);
            pack_xh_sh(xh_addr[0]);
        }
        // Shared expert down (BFP8 HiFi2, rows = T)
        const uint32_t sh_slot = nu_hot & 1u;
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
        mvmul_setup(TT_Q38_WFMT_BFP8, kKT, xh_addr[sh_slot], true, false);
        noc_wait_id(NOC0_BASE, sh_slot);
        mvmul_strip_hifi2(st_addr[sh_slot], out_addr[0], kKT, TT_Q38_WFMT_BFP8, false);
        if (n_wp > 0u) {
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t p = 0u; p < n_wp; ++p) {
                const float *wp = (const float *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 1024u + p * 512u);
                for (uint32_t t = 0u; t < T; ++t)
                    for (uint32_t l = 0u; l < 16u; ++l) acc[t][l] = acc[t][l] + wp[t * 16u + l];
            }
        }
        const float *so = (const float *)out_addr[0];
        float *out_s = (float *)out_addr[1];
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t l = 0u; l < 16u; ++l) {
                out_s[t * 16u + l] = acc[t][l] + so[t * 16u + l];
            }
        }
        FENCE_L1();
        for (uint32_t t = 0u; t < T; ++t) {
            noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + (c * T + t) * (TT_DS41_DIM_CHIP * 4u) + s * 64u,
                            out_addr[1] + t * 64u, 64u, ID_SYNC);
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
[[gnu::noinline, gnu::optimize("Os")]] static void ds41_ver_head(const Ds41TailDesc &td, const Ds41VerifyDesc &v, volatile BmStatus &st, bool bf16_logits) {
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
[[gnu::noinline, gnu::optimize("Os")]] static void ds41_forward_verify(const BmCmd &cmd, volatile BmStatus &st) {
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
        if (owner && (l == 0u || l == g.engram_layer[0] || l == g.engram_layer[1])) {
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
        // Overlap FFN hc_fn + norm DRAM prefetch with Attention mHC post!
        if (owner) {
            ds41_mhc_owner_load(ld.fn_ffn_dram, ld.ffn_norm_dram);
            ds41_ver_mhc_post_owner(T, TT_BM_L1_SUB_BUF_ADDR);
        }
        // MoE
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
        // Overlap next layer's Attention hc_fn + norm prefetch with MoE mHC post (skip Engram layers which use ID_PREFETCH)!
        if (owner) {
            const uint32_t nl = l + 1u;
            if (nl < n_layers && nl != g.engram_layer[0] && nl != g.engram_layer[1]) {
                const Ds41LayerDesc &nld = ds41_ldesc(nl);
                ds41_mhc_owner_load(nld.fn_attn_dram, nld.attn_norm_dram);
            }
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
[[gnu::noinline, gnu::optimize("Os")]] static void ds41_rollback(const BmCmd &cmd, volatile BmStatus &st) {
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
