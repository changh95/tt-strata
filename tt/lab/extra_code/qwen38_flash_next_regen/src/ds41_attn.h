// tt-strata Q-D D3-3c/d: DeepSeek's attention on the device (docs/tt/deepseek-lab.md "D3-0", "D3-3c", "D3-3d"): TP4 matvecs on the
// Tensix FPU and the scalar steps of ds41_attn_math.h. One call is one layer's attention for one token (R = 1):
//   1  wq_a + wkv (BFP8), the compressor's wkv / wgate (BF16, kv sources) and the indexer's weights_proj (BF16, chip 0, index
//      sources) in one pass, gathered across chips;
//   2  root: q_norm -> BF16 for wq_b; kv_norm + RoPE -> this position's window latent into the ring; kv sources: the compressor
//      (ratio 2: two slots pooled by a per-dim softmax; ratio 1: every token) -> rms_norm -> the index key (ix_wk, k_norm, RoPE)
//      and the compressed latent (RoPE) appended to the layer's caches; index sources: the indexer's head weights; when the layer's
//      compressed rows n <= 512 every row is selected here;
//   3  wq_b (the chip's 16 heads, local);
//   3b index sources with n > 512: the indexer's q (ix_wq_b, gathered), each chip scoring a quarter of the rows on its helpers,
//      each root's top-512, gathered and merged into the same selection on every chip;
//   4  7 helpers a head: online-softmax partials over the window rows then the selected compressed rows;
//   5  one merger a head: the sink, the inverse RoPE, BF16;
//   6  wo_a (2 local groups), gathered;  7-8  every helper to BF16, wo_b, gathered: y.
// Included by brisc_ds41_bm.cpp inside namespace ds41bm.
#pragma once

#include "ds41_attn_math.h"

// R = 1 matvec of up to three strip segments on the helpers. Segment g: n strips (K = k, format wfmt, sb bytes in DRAM; strip s on
// channel s & 7 at dram + (s >> 3) * sb), input x (BF16 in L1); strip s's 16 FP32 go to the root at out + (base + s) * 64. The
// segments' strips are dealt to the helpers in order (helper h takes the h-th, h + nh-th, ...); returns once its writes landed.
struct Ds41MvSeg {
    uint32_t dram, sb, wfmt, k, x, n, base;
};

static void ds41_mv_segs(const Ds41MvSeg *seg, uint32_t n_seg, uint32_t out) {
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
        if (sg.wfmt != cur_fmt || sg.x != cur_x || sg.k != cur_k) {
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(sg.wfmt, sg.k / 16u, sg.x, true, true);
            cur_fmt = sg.wfmt;
            cur_x = sg.x;
            cur_k = sg.k;
        }
        noc_read_async(g_cfg.dram_coord[s & 7u], sg.dram + (s >> 3) * sg.sb, TT_DS41_L1_W_STAGE_ADDR, sg.sb, 0u);
        noc_wait_id(NOC0_BASE, 0u);
        const uint32_t out_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + (i & 7u) * 64u;
        if (wr_infl == 8u) {
            noc_wait_id(NOC0_BASE, ID_SYNC);
            wr_infl = 0u;
        }
        if (sg.wfmt == TT_Q38_WFMT_BFP4) {                                   // BFP4 LoFi; BFP8 and BF16 HiFi2 (as the proxy models them)
            mvmul_strip_groups<false>(TT_DS41_L1_W_STAGE_ADDR, sg.x, sg.k * 2u, out_l1, 64u, sg.k / 16u, sg.wfmt, 1u);
        } else {
            mvmul_strip_groups<true>(TT_DS41_L1_W_STAGE_ADDR, sg.x, sg.k * 2u, out_l1, 64u, sg.k / 16u, sg.wfmt, 1u);
        }
        noc_write_async(g_cfg.root_noc0, out + (sg.base + s) * 64u, out_l1, 64u, ID_SYNC);
        ++wr_infl;
    }
    noc_wait_id(NOC0_BASE, ID_SYNC);
}

// One segment, double-buffered through both staging slots (the long local matvecs: wq_b, wo_a, wo_b). x1 for strips s >= n0.
static void ds41_mv_helpers(uint32_t dram, uint32_t k, uint32_t n_strips, uint32_t wfmt, uint32_t sb, uint32_t x0, uint32_t x1,
                            uint32_t n0, uint32_t out) {
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t count = (n_strips > h) ? ((n_strips - 1u - h) / nh + 1u) : 0u;
    if (count == 0u) {
        return;
    }
    const uint32_t k_tiles = k / 16u;
    uint32_t x_cur = (h < n0) ? x0 : x1;
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
    mvmul_setup(wfmt, k_tiles, x_cur, true, true);
    for (uint32_t i = 0u; i < 2u && i < count; ++i) {
        const uint32_t s = h + i * nh;
        noc_read_async(g_cfg.dram_coord[s & 7u], dram + (s >> 3) * sb, TT_DS41_L1_W_STAGE_ADDR + (i & 1u) * TT_DS41_W_SLOT_STRIDE,
                       sb, i & 1u);
    }
    uint32_t wr_infl = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t s = h + i * nh;
        const uint32_t slot = i & 1u;
        const uint32_t xs = (s < n0) ? x0 : x1;
        if (xs != x_cur) {
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(wfmt, k_tiles, xs, true, true);
            x_cur = xs;
        }
        noc_wait_id(NOC0_BASE, slot);
        const uint32_t stage = TT_DS41_L1_W_STAGE_ADDR + slot * TT_DS41_W_SLOT_STRIDE;
        const uint32_t out_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + (i & 7u) * 64u;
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
            mvmul_strip_groups<false>(stage, x_cur, k * 2u, out_l1, 64u, k_tiles, wfmt, 1u, nc, na, nb, slot);
        } else {
            mvmul_strip_groups<true>(stage, x_cur, k * 2u, out_l1, 64u, k_tiles, wfmt, 1u, nc, na, nb, slot);
        }
        noc_write_async(g_cfg.root_noc0, out + s * 64u, out_l1, 64u, ID_SYNC);
        ++wr_infl;
    }
    noc_wait_id(NOC0_BASE, ID_SYNC);
}

// One layer's attention inputs (all DRAM addresses; strips on all 8 channels, the rest on channel 0). 128 B: the start of the misc
// block every core holds at TT_DS41_L1_ATT_MISC_ADDR.
struct Ds41AttnDesc {
    uint32_t wa_dram, wa_sb;            // wq_a (20 strips) + wkv (8) of this chip, K 5120, BFP8
    uint32_t wqb_dram, wqb_sb;          // wq_b: this chip's 16 heads, 512 strips, K 1280, BFP8
    uint32_t woa_dram, woa_sb;          // wo_a: this chip's 2 groups, 128 strips, K 4096, BFP8
    uint32_t wob_dram, wob_sb;          // wo_b: this chip's 1,280 rows, 80 strips, K 8192, BFP8
    uint32_t ring_dram;                 // the window ring: slot s on channel s & 7 at ring + (s >> 3) * 1024, BF16 [512]
    uint32_t pos;                       // this token's position
    uint32_t flags;                     // TT_DS41_ATT_*
    uint32_t ratio;                     // 0, 1 or 2
    uint32_t cmp_dram, cmp_sb, cmp_n;   // kv sources: cmp_wkv (8 strips) [+ cmp_wgate (8) at ratio 2] of this chip, BF16 K 5120
    uint32_t ixp_dram, ixp_sb, ixp_n;   // index sources: ix_proj [32][5120] BF16, its 2 strips on chip 0 (ixp_n = 2 there, else 0)
    uint32_t ixq_dram, ixq_sb;          // index sources: ix_wq_b, this chip's 1,024 rows (64 strips), BF16 K 1280
    uint32_t ixk_dram;                  // kv sources: ix_wk [128][512] BF16, channel 0
    uint32_t state_dram;                // ratio-2 kv sources: ks [2][512], ss [2][512] FP32, channel 0
    uint32_t ckv_dram;                  // the compressed latents attended / appended: row r on ch r & 7 at + (r >> 3) * 1024, BF16 [512]
    uint32_t ik_dram;                   // the index keys read / appended: row r on ch r & 7 at + (r >> 3) * 512, FP32 [128]
    uint32_t pad[8];
};
static_assert(sizeof(Ds41AttnDesc) == 128u);

static inline const float *ds41_att_misc() {
    return (const float *)TT_DS41_L1_ATT_MISC_ADDR;
}

// The selected compressed rows (every core): [count, row 0, row 1, ...].
static inline volatile uint32_t *ds41_att_topk() {
    return (volatile uint32_t *)TT_DS41_L1_ATT_TOPK_ADDR;
}

// Root, step 2 of a kv source: the compressor and, when a group completes, the index key and the compressed latent.
static void ds41_attn_compress_root(const Ds41AttnDesc &a, const float *cmp_kv, const float *cmp_sc) {
    const float *misc = ds41_att_misc();
    const float eps = misc[TT_DS41_ATT_MISC_EPS];
    const float *cs_g = misc + TT_DS41_ATT_MISC_CSG;
    float *lat = (float *)TT_DS41_L1_ROOT_VEC_ADDR + 2816u;              // [512] after qa, kv, cmp kv, cmp score
    float *key = lat + TT_DS41_HEAD_DIM;                                  // [128]
    bool done = false;
    if (a.ratio == 2u) {
        float *st = (float *)TT_DS41_L1_ROOT_STATE_ADDR;                  // ks [2][512], ss [2][512]
        noc_read_async(g_cfg.dram_coord[0], a.state_dram, TT_DS41_L1_ROOT_STATE_ADDR, TT_DS41_CMP_STATE_BYTES, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        const uint32_t slot = a.pos & 1u;
        for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
            st[slot * TT_DS41_HEAD_DIM + d] = cmp_kv[d];
            st[2u * TT_DS41_HEAD_DIM + slot * TT_DS41_HEAD_DIM + d] = cmp_sc[d];
        }
        noc_write_async(g_cfg.dram_coord[0], a.state_dram, TT_DS41_L1_ROOT_STATE_ADDR, TT_DS41_CMP_STATE_BYTES, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        if (slot == 1u) {
            ds41_cmp_pool2(st, st + 2u * TT_DS41_HEAD_DIM, lat);
            done = true;
        }
    } else {
        for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
            lat[d] = cmp_kv[d];
        }
        done = true;
    }
    if (!done) {
        return;
    }
    const float r = ds41_rms_scale(lat, TT_DS41_HEAD_DIM, 1.0f / float(TT_DS41_HEAD_DIM), eps);
    const float *cn = misc + TT_DS41_ATT_MISC_CMPN;
    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
        lat[d] = lat[d] * r * cn[d];
    }
    const uint32_t row = a.pos / a.ratio;
    if (a.flags & TT_DS41_ATT_INDEX_SOURCE) {
        const uint16_t *wk = (const uint16_t *)TT_DS41_L1_ROOT_IXK_ADDR;
        for (uint32_t c0 = 0u; c0 < TT_DS41_INDEX_DIM; c0 += 16u) {      // ix_wk 16 rows (16 KB) at a time
            noc_read_async(g_cfg.dram_coord[0], a.ixk_dram + c0 * TT_DS41_HEAD_DIM * 2u, TT_DS41_L1_ROOT_IXK_ADDR,
                           16u * TT_DS41_HEAD_DIM * 2u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t i = 0u; i < 16u; ++i) {
                float acc = 0.0f;
                for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                    acc = acc + lat[d] * q38_bf16_to_f32(wk[i * TT_DS41_HEAD_DIM + d]);
                }
                key[c0 + i] = acc;
            }
        }
        const float rk = ds41_rms_scale(key, TT_DS41_INDEX_DIM, 1.0f / float(TT_DS41_INDEX_DIM), eps);
        const float *kn = misc + TT_DS41_ATT_MISC_IXKN;
        for (uint32_t i = 0u; i < TT_DS41_INDEX_DIM; ++i) {
            key[i] = key[i] * rk * kn[i];
        }
        ds41_rope_tail128(key, cs_g);
        noc_write_async(g_cfg.dram_coord[row & 7u], a.ik_dram + (row >> 3) * 512u, uint32_t(uintptr_t(key)), 512u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
    }
    ds41_rope_tail(lat, cs_g, false);
    uint16_t *lb = (uint16_t *)TT_DS41_L1_ATT_OUT_ADDR;
    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
        lb[d] = q38_f32_to_bf16(lat[d]);
    }
    noc_write_async(g_cfg.dram_coord[row & 7u], a.ckv_dram + (row >> 3) * 1024u, TT_DS41_L1_ATT_OUT_ADDR, 1024u, ID_SYNC);
    noc_wait_id(NOC0_BASE, ID_SYNC);
}

// Root: the selection from the gathered per-chip top-512 lists (or every row when n <= 512) into TOPK, multicast.
static void ds41_attn_select_root(uint32_t n, bool merged) {
    volatile uint32_t *tk = ds41_att_topk();
    uint32_t k = 0u;
    if (!merged) {
        for (uint32_t r = 0u; r < n; ++r) {
            tk[1u + r] = r;
        }
        k = n;
    } else {
        const auto *all = (const Ds41ScoreRow *)TT_DS41_L1_ATT_PAIRS_AG_ADDR;
        auto *sel = (Ds41ScoreRow *)TT_DS41_L1_ROOT_SEL_ADDR;
        const uint32_t m = ds41_topk_pairs(all, TT_DS41_CHIPS * TT_DS41_INDEX_TOPK, TT_DS41_INDEX_TOPK, sel);
        uint32_t valid = 0u;
        for (uint32_t i = 0u; i < m; ++i) {
            if (sel[i].row < n) {
                sel[valid++] = sel[i];
            }
        }
        k = ds41_rows_ascending(sel, valid, n, (uint32_t *)TT_DS41_L1_ROOT_BITS_ADDR, (uint32_t *)(TT_DS41_L1_ATT_TOPK_ADDR + 4u));
    }
    tk[0] = k;
    mcast_all_src_dst(TT_DS41_L1_ATT_TOPK_ADDR, TT_DS41_L1_ATT_TOPK_ADDR, 2112u);
}

// One layer's attention for one token, all cores: X_ACT = the normed input (BF16 [5120]) and the misc block on every core.
// On return y (FP32 [5120], [chip][80][16] = global order) is in SUB_BUF on every core.
static void ds41_attn_layer(const Ds41AttnDesc &a) {
    const bool helper = !g_cfg.is_lead;
    const bool root = g_cfg.core_idx == 0u;
    const uint32_t c = g_cfg.chip_idx;
    const float *misc = ds41_att_misc();
    const float eps = misc[TT_DS41_ATT_MISC_EPS];
    const float *cs = misc + TT_DS41_ATT_MISC_CSP;
    const bool compressed = (a.flags & TT_DS41_ATT_COMPRESSED) != 0u;
    const bool kv_src = (a.flags & TT_DS41_ATT_KV_SOURCE) != 0u;
    const bool ix_src = (a.flags & TT_DS41_ATT_INDEX_SOURCE) != 0u;
    const uint32_t n_cmp = compressed ? (a.pos + 1u) / a.ratio : 0u;        // compressed rows after this token
    const bool scored = ix_src && n_cmp > TT_DS41_INDEX_TOPK;
    constexpr uint32_t kWa = 28u, kWaQ = TT_DS41_Q_LORA_CHIP / 16u;
    constexpr uint32_t kStep1 = 46u;                                         // strips a chip in step 1's gather: 28 + 16 + 2
    constexpr uint32_t kStep1Stride = kStep1 * 64u;

    // 1: wq_a + wkv [+ compressor] [+ ix_proj], gathered -> [chip][46][16] FP32 in SUB_BUF everywhere.
    ++g_round;
    uint32_t seq = g_round;
    if (helper) {
        const Ds41MvSeg seg[3] = {{a.wa_dram, a.wa_sb, TT_Q38_WFMT_BFP8, TT_DS41_DIM, TT_BM_L1_X_ACT_ADDR, kWa, 0u},
                                  {a.cmp_dram, a.cmp_sb, TT_Q38_WFMT_BF16, TT_DS41_DIM, TT_BM_L1_X_ACT_ADDR, kv_src ? a.cmp_n : 0u, kWa},
                                  {a.ixp_dram, a.ixp_sb, TT_Q38_WFMT_BF16, TT_DS41_DIM, TT_BM_L1_X_ACT_ADDR, ix_src ? a.ixp_n : 0u, 44u}};
        ds41_mv_segs(seg, 3u, TT_BM_L1_SUB_BUF_ADDR + c * kStep1Stride);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, kStep1Stride, seq);
    } else {
        wait_round(seq);
    }

    // 2: root: q_norm, the window latent, the compressor, the indexer's head weights, the selection when n <= 512.
    ++g_round;
    seq = g_round;
    if (root) {
        const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR;
        float *qa = (float *)TT_DS41_L1_ROOT_VEC_ADDR;
        float *kv = qa + TT_DS41_Q_LORA;
        float *ckv = kv + TT_DS41_HEAD_DIM;
        float *csc = ckv + TT_DS41_HEAD_DIM;
        const uint32_t ns = kv_src ? a.cmp_n : 0u;
        for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
            const float *g = ag + cc * kStep1 * 16u;
            for (uint32_t s = 0u; s < kWa; ++s) {
                for (uint32_t l = 0u; l < 16u; ++l) {
                    if (s < kWaQ) {
                        qa[cc * TT_DS41_Q_LORA_CHIP + s * 16u + l] = g[s * 16u + l];
                    } else {
                        kv[cc * TT_DS41_KV_CHIP + (s - kWaQ) * 16u + l] = g[s * 16u + l];
                    }
                }
            }
            for (uint32_t s = 0u; s < ns; ++s) {                              // cmp_wkv rows 128 cc.., then cmp_wgate's
                for (uint32_t l = 0u; l < 16u; ++l) {
                    float *dst = (s < 8u) ? (ckv + cc * 128u + s * 16u + l) : (csc + cc * 128u + (s - 8u) * 16u + l);
                    *dst = g[(kWa + s) * 16u + l];
                }
            }
        }
        const float rq = ds41_rms_scale(qa, TT_DS41_Q_LORA, 1.0f / float(TT_DS41_Q_LORA), eps);
        uint16_t *xq = (uint16_t *)TT_BM_L1_X_ACT_ADDR;
        const float *wqn = misc + TT_DS41_ATT_MISC_QN;
        for (uint32_t i = 0u; i < TT_DS41_Q_LORA; ++i) {
            xq[i] = q38_f32_to_bf16(qa[i] * rq * wqn[i]);
        }
        const float rk = ds41_rms_scale(kv, TT_DS41_HEAD_DIM, 1.0f / float(TT_DS41_HEAD_DIM), eps);
        const float *wkn = misc + TT_DS41_ATT_MISC_KVN;
        for (uint32_t i = 0u; i < TT_DS41_HEAD_DIM; ++i) {
            kv[i] = kv[i] * rk * wkn[i];
        }
        ds41_rope_tail(kv, cs, false);
        uint16_t *kvb = (uint16_t *)TT_DS41_L1_ATT_OUT_ADDR;
        for (uint32_t i = 0u; i < TT_DS41_HEAD_DIM; ++i) {
            kvb[i] = q38_f32_to_bf16(kv[i]);
        }
        const uint32_t slot = a.pos % TT_DS41_WINDOW;
        noc_write_async(g_cfg.dram_coord[slot & 7u], a.ring_dram + (slot >> 3) * 1024u, TT_DS41_L1_ATT_OUT_ADDR, 1024u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        if (kv_src) {
            ds41_attn_compress_root(a, ckv, csc);
        }
        if (ix_src) {
            float *w = (float *)(TT_DS41_L1_ATT_MISC_ADDR + TT_DS41_ATT_MISC_W * 4u);
            constexpr float kW = 0.015625f;                                  // 128^-0.5 * 32^-0.5 = 1 / 64
            for (uint32_t i = 0u; i < TT_DS41_INDEX_HEADS; ++i) {
                w[i] = ag[44u * 16u + i] * kW;                                // chip 0's ix_proj strips (44, 45)
            }
            mcast_all_src_dst(TT_DS41_L1_ATT_MISC_ADDR + TT_DS41_ATT_MISC_W * 4u, TT_DS41_L1_ATT_MISC_ADDR + TT_DS41_ATT_MISC_W * 4u,
                              128u);
            if (!scored) {
                ds41_attn_select_root(n_cmp, false);
            }
        }
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, TT_DS41_Q_LORA * 2u);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 3: wq_b (local heads): q [16][512] FP32 in SUB_BUF everywhere.
    ++g_round;
    seq = g_round;
    constexpr uint32_t kQb = TT_DS41_HEADS_CHIP * TT_DS41_HEAD_DIM / 16u;
    if (helper) {
        ds41_mv_helpers(a.wqb_dram, TT_DS41_Q_LORA, kQb, TT_Q38_WFMT_BFP8, a.wqb_sb, TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, kQb,
                        TT_BM_L1_SUB_BUF_ADDR);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(g_cfg.num_helpers, seq);
        mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_SUB_BUF_ADDR, kQb * 64u);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 3b: the indexer when n > 512: its q gathered; each chip's quarter of rows scored in 16-row blocks; each root's top-512;
    //     the lists gathered and merged.
    if (scored) {
        ++g_round;
        seq = g_round;
        if (helper) {
            const Ds41MvSeg sg = {a.ixq_dram, a.ixq_sb, TT_Q38_WFMT_BF16, TT_DS41_Q_LORA, TT_BM_L1_X_ACT_ADDR, 64u, 0u};
            ds41_mv_segs(&sg, 1u, TT_DS41_L1_ATT_IXQ_AG_ADDR + c * 4096u);
            round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
            wait_round(seq);
        } else if (root) {
            round_gather_eth(g_cfg.num_helpers, TT_DS41_L1_ATT_IXQ_AG_ADDR, 4096u, seq);
        } else {
            wait_round(seq);
        }
        const uint32_t r0 = c * n_cmp / TT_DS41_CHIPS, r1 = (c + 1u) * n_cmp / TT_DS41_CHIPS;
        const uint32_t nblk = (r1 - r0 + 15u) / 16u;
        ++g_round;
        seq = g_round;
        if (helper) {
            float *q = (float *)TT_DS41_L1_ATT_KV_ADDR;                       // [32][128] F32 = 16 KB
            const float *qs = (const float *)TT_DS41_L1_ATT_IXQ_AG_ADDR;
            for (uint32_t i = 0u; i < TT_DS41_INDEX_HEADS * TT_DS41_INDEX_DIM; ++i) {
                q[i] = qs[i];
            }
            for (uint32_t hh = 0u; hh < TT_DS41_INDEX_HEADS; ++hh) {
                ds41_rope_tail128(q + hh * TT_DS41_INDEX_DIM, cs);
            }
            const float *w = misc + TT_DS41_ATT_MISC_W;
            float *keys = q + TT_DS41_INDEX_HEADS * TT_DS41_INDEX_DIM;         // [16][128] F32 = 8 KB
            float *sc = (float *)TT_DS41_L1_ATT_PART_ADDR;                     // 16 scores
            for (uint32_t b = g_cfg.helper_idx; b < nblk; b += g_cfg.num_helpers) {
                const uint32_t rb = r0 + b * 16u;
                for (uint32_t i = 0u; i < 16u && rb + i < r1; ++i) {
                    const uint32_t r = rb + i;
                    noc_read_async(g_cfg.dram_coord[r & 7u], a.ik_dram + (r >> 3) * 512u, uint32_t(uintptr_t(keys + i * 128u)), 512u,
                                   ID_SYNC);
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);
                for (uint32_t i = 0u; i < 16u; ++i) {
                    sc[i] = (rb + i < r1) ? ds41_index_score(q, w, keys + i * 128u) : TT_DS41_ATTN_NEG_INF;
                }
                noc_write_async(g_cfg.root_noc0, TT_DS41_L1_ROOT_SCORES_ADDR + b * 64u, TT_DS41_L1_ATT_PART_ADDR, 64u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
            round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
            wait_round(seq);
        } else if (root) {
            round_collect(g_cfg.num_helpers, seq);
            const float *scores = (const float *)TT_DS41_L1_ROOT_SCORES_ADDR;
            auto *pairs = (Ds41ScoreRow *)TT_DS41_L1_ATT_PAIRS_AG_ADDR + c * TT_DS41_INDEX_TOPK;   // this chip's slot of the gather
            auto *tmp = (Ds41ScoreRow *)TT_DS41_L1_ROOT_SEL_ADDR;
            uint32_t m = 0u;
            for (uint32_t r = r0; r < r1; r += 256u) {                       // stream the quarter through a running top-512
                const uint32_t cnt = (r1 - r < 256u) ? (r1 - r) : 256u;
                for (uint32_t i = 0u; i < m; ++i) {
                    tmp[TT_DS41_INDEX_TOPK + i] = tmp[i];
                }
                for (uint32_t i = 0u; i < cnt; ++i) {
                    tmp[TT_DS41_INDEX_TOPK + m + i] = Ds41ScoreRow{scores[r - r0 + i], r + i};
                }
                m = ds41_topk_pairs(tmp + TT_DS41_INDEX_TOPK, m + cnt, TT_DS41_INDEX_TOPK, tmp);
            }
            for (uint32_t i = 0u; i < TT_DS41_INDEX_TOPK; ++i) {
                pairs[i] = (i < m) ? tmp[i] : Ds41ScoreRow{TT_DS41_ATTN_NEG_INF, 0xFFFFFFFFu};
            }
            round_release(seq);
        } else {
            wait_round(seq);
        }
        ++g_round;
        seq = g_round;
        if (root) {
            bm_ring_ag_prime(TT_DS41_L1_ATT_PAIRS_AG_ADDR, 4096u);
            bm_ag_and_mcast_root(TT_DS41_L1_ATT_PAIRS_AG_ADDR, 4096u);
            ds41_attn_select_root(n_cmp, true);
            round_release(seq);
        } else {
            wait_round(seq);
        }
    }

    // 4: helper (head h / 7, part h % 7): the online partial over its rows of [window rows..., selected compressed rows...].
    ++g_round;
    seq = g_round;
    constexpr float kScale = 0.044194173824159216f;                          // 512 ^ -0.5
    if (helper) {
        const uint32_t hh = g_cfg.helper_idx, head = hh / TT_DS41_ATTN_PARTS, part = hh % TT_DS41_ATTN_PARTS;
        float *q = (float *)TT_DS41_L1_ATT_Q_ADDR;
        const float *qs = (const float *)TT_BM_L1_SUB_BUF_ADDR + head * TT_DS41_HEAD_DIM;
        for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
            q[d] = qs[d];
        }
        ds41_rope_tail(q, cs, false);
        uint32_t slots[TT_DS41_WINDOW];
        const uint32_t nw = ds41_window_slots(a.pos, slots);
        const volatile uint32_t *tk = ds41_att_topk();
        const uint32_t nk = compressed ? tk[0] : 0u;
        uint32_t first = 0u, count = 0u;
        ds41_attn_part_rows(nw + nk, part, first, count);
        float *pp = (float *)TT_DS41_L1_ATT_PART_ADDR;
        ds41_attn_part_init(pp);
        for (uint32_t j0 = 0u; j0 < count; j0 += TT_DS41_ATTN_CHUNK) {
            const uint32_t cn = (count - j0 < TT_DS41_ATTN_CHUNK) ? (count - j0) : TT_DS41_ATTN_CHUNK;
            for (uint32_t j = 0u; j < cn; ++j) {
                const uint32_t idx = first + j0 + j;
                uint32_t ch, addr;
                if (idx < nw) {
                    ch = slots[idx] & 7u;
                    addr = a.ring_dram + (slots[idx] >> 3) * 1024u;
                } else {
                    const uint32_t r = tk[1u + idx - nw];
                    ch = r & 7u;
                    addr = a.ckv_dram + (r >> 3) * 1024u;
                }
                noc_read_async(g_cfg.dram_coord[ch], addr, TT_DS41_L1_ATT_KV_ADDR + j * 1024u, 1024u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            ds41_attn_part_add(q, (const uint16_t *)TT_DS41_L1_ATT_KV_ADDR, cn, kScale, pp);
        }
        round_contribute(TT_DS41_L1_ATT_PART_ADDR, TT_DS41_L1_ATT_ROOT_PARTS_ADDR + hh * (TT_DS41_ATTN_PART_STRIDE * 4u),
                         TT_DS41_ATTN_PART_STRIDE * 4u, hh, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(g_cfg.num_helpers, seq);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 5: merger of each head (part 0): its 7 partials + the sink -> BF16 [512] into the root's X_ACT at head * 1 KB.
    ++g_round;
    seq = g_round;
    const bool merger = helper && (g_cfg.helper_idx % TT_DS41_ATTN_PARTS) == 0u;
    if (merger) {
        const uint32_t head = g_cfg.helper_idx / TT_DS41_ATTN_PARTS;
        constexpr uint32_t kPartBytes = TT_DS41_ATTN_PART_STRIDE * 4u;
        noc_read_async(g_cfg.root_noc0, TT_DS41_L1_ATT_ROOT_PARTS_ADDR + head * TT_DS41_ATTN_PARTS * kPartBytes,
                       TT_DS41_L1_ATT_PARTS_ADDR, TT_DS41_ATTN_PARTS * kPartBytes, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        float *o = (float *)TT_DS41_L1_ATT_OUT_ADDR;
        ds41_attn_merge((const float *)TT_DS41_L1_ATT_PARTS_ADDR, TT_DS41_ATTN_PARTS,
                        misc[TT_DS41_ATT_MISC_SINK + c * TT_DS41_HEADS_CHIP + head], cs, o);
        uint16_t *ob = (uint16_t *)TT_DS41_L1_ATT_OUT_ADDR;                   // in place: o[d] is read before ob[d] overwrites o[d / 2]
        for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
            ob[d] = q38_f32_to_bf16(o[d]);
        }
        round_contribute(TT_DS41_L1_ATT_OUT_ADDR, TT_BM_L1_X_ACT_ADDR + head * 1024u, 1024u, head, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(TT_DS41_HEADS_CHIP, seq);
        const uint32_t *src = (const uint32_t *)TT_BM_L1_X_ACT_ADDR;
        uint32_t *dbg = (uint32_t *)TT_DS41_L1_ATT_HEADS_DBG_ADDR;
        for (uint32_t i = 0u; i < TT_DS41_HEADS_CHIP * 256u; ++i) {
            dbg[i] = src[i];
        }
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, TT_DS41_HEADS_CHIP * 1024u);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 6: wo_a (2 local groups of 8 heads), gathered -> [chip][128][16] FP32.
    ++g_round;
    seq = g_round;
    constexpr uint32_t kOa = TT_DS41_O_GROUPS_CHIP * TT_DS41_O_LORA / 16u;
    constexpr uint32_t kOaStride = kOa * 64u;
    if (helper) {
        ds41_mv_helpers(a.woa_dram, TT_DS41_HEADS_CHIP / TT_DS41_O_GROUPS_CHIP * TT_DS41_HEAD_DIM, kOa, TT_Q38_WFMT_BFP8, a.woa_sb,
                        TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR + 8192u, kOa / 2u, TT_BM_L1_SUB_BUF_ADDR + c * kOaStride);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, kOaStride, seq);
    } else {
        wait_round(seq);
    }

    // 7 + 8: every helper turns the gathered 8,192 FP32 into BF16 X_ACT itself, then wo_b, gathered -> y [chip][80][16].
    ++g_round;
    seq = g_round;
    constexpr uint32_t kOb = TT_DS41_DIM_CHIP / 16u;
    constexpr uint32_t kObStride = kOb * 64u;
    if (helper) {
        const float *src = (const float *)TT_BM_L1_SUB_BUF_ADDR;
        uint16_t *dst = (uint16_t *)TT_BM_L1_X_ACT_ADDR;
        for (uint32_t i = 0u; i < TT_DS41_O_GROUPS * TT_DS41_O_LORA; ++i) {
            dst[i] = q38_f32_to_bf16(src[i]);
        }
        ds41_mv_helpers(a.wob_dram, TT_DS41_O_GROUPS * TT_DS41_O_LORA, kOb, TT_Q38_WFMT_BFP8, a.wob_sb, TT_BM_L1_X_ACT_ADDR,
                        TT_BM_L1_X_ACT_ADDR, kOb, TT_BM_L1_SUB_BUF_ADDR + c * kObStride);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, kObStride, seq);
    } else {
        wait_round(seq);
    }
}
