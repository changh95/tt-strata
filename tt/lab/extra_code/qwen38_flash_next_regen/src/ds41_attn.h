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

#include "ds41_desc.h"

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
        // Phase 2B: store index keys directly as BF16 (256 B/row vs 512 B F32; bit-identical to FPU indexer, 2x smaller & faster)
        uint16_t *kb = (uint16_t *)TT_DS41_L1_ATT_OUT_ADDR;
        for (uint32_t i = 0u; i < TT_DS41_INDEX_DIM; ++i) {
            kb[i] = q38_f32_to_bf16(key[i]);
        }
        FENCE_L1();
        noc_write_async(g_cfg.dram_coord[row & 7u], a.ik_dram + (row >> 3) * 256u, TT_DS41_L1_ATT_OUT_ADDR, 256u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
    }
    ds41_rope_tail(lat, cs_g, false);
    uint16_t *lb = (uint16_t *)TT_DS41_L1_ATT_OUT_ADDR;
    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
        lb[d] = q38_f32_to_bf16(lat[d]);
    }
    FENCE_L1();
    noc_write_async(g_cfg.dram_coord[row & 7u], a.ckv_dram + (row >> 3) * 1024u, TT_DS41_L1_ATT_OUT_ADDR, 1024u, ID_SYNC);
    noc_wait_id(NOC0_BASE, ID_SYNC);
}

// Root: the selection from the gathered per-chip top-512 lists (or every row when n <= 512) into TOPK, multicast.
template<typename Load>
static uint32_t ds41_root_radix_topk(uint32_t n, uint32_t k, uint32_t pin, Load load, Ds41ScoreRow *out);
static_assert(0x2000u + TT_DS41_CHIPS * TT_DS41_INDEX_TOPK * 8u <= 0x10000u, "D5-1: the merge's candidates inside the root's selection scratch");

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
        // D5-1: the 4 lists without their padding (row >= n). Each list ascends by row and the quarters ascend, so the array order is
        // then the row order, and the radix top-512 on (score descending, index ascending) selects the same set as the replace-worst
        // scan's (score descending, row ascending) did (ds41_topk_pairs, O(n k): about 3 ms a scoring layer). -0.0 is read as +0.0,
        // as the float compare sees them (index scores sum from +0.0, so -0.0 does not occur; this keeps the claim unconditional).
        auto *cand = (Ds41ScoreRow *)(TT_DS41_L1_ROOT_SCORES_ADDR + 0x2000u);   // after the radix's piece buffer and histogram
        uint32_t m = 0u;
        for (uint32_t i = 0u; i < TT_DS41_CHIPS * TT_DS41_INDEX_TOPK; ++i) {
            if (all[i].row < n) {
                cand[m++] = all[i];
            }
        }
        // Phase 3: precompute ds41_fkey once into L1 keys[<=2048] instead of 5 load()+ds41_fkey() passes (bit-identical to ds41_root_radix_topk)
        uint32_t *keys = (uint32_t *)(TT_DS41_L1_ROOT_SCORES_ADDR + 0x8000u);
        for (uint32_t i = 0u; i < m; ++i) {
            const float sc = cand[i].score;
            keys[i] = ds41_fkey((sc == 0.0f) ? 0.0f : sc);
        }
        uint32_t prefix = 0u, pmask = 0u, need = TT_DS41_INDEX_TOPK;
        if (m > TT_DS41_INDEX_TOPK) {
            uint32_t *hist = (uint32_t *)(TT_DS41_L1_ROOT_SCORES_ADDR + 4096u);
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
                sel[valid++] = cand[i];
            }
        }
        k = ds41_rows_ascending(sel, valid, n, nullptr, (uint32_t *)(TT_DS41_L1_ATT_TOPK_ADDR + 4u));
    }
    tk[0] = k;
    mcast_all_src_dst(TT_DS41_L1_ATT_TOPK_ADDR, TT_DS41_L1_ATT_TOPK_ADDR, 2112u);
}


// ---------------------------------------------------------------------------------------------------------------------------------
// D4a-1: the index scores of a chip's quarter live in DRAM (no row cap): value i in 16-value groups G = i / 16 on channel
// (G >> 3) & 7 at base + (G >> 6) * 512 + (G & 7) * 64, so 8 groups (512 B) share a channel. The root selects from them with a
// radix selection on ds41_fkey (score descending, then index ascending: the same total order as ds41_topk_pairs).
static void ds41_pf_ag8(uint32_t dst_base, uint32_t ch_bytes);       // ds41_pf.h

static inline void ds41_grp_addr(uint32_t base, uint32_t g, uint32_t &ch, uint32_t &addr) {
    ch = (g >> 3) & 7u;
    addr = base + (g >> 6) * 512u + (g & 7u) * 64u;
}

// Root: values [i0, i0 + cnt) of a quarter array into buf (i0 a multiple of 128, cnt <= 1,024): runs of 8 groups, one read each.
static void ds41_root_load_vals(uint32_t base, uint32_t i0, uint32_t cnt, float *buf) {
    const uint32_t g0 = i0 / 16u, g1 = (i0 + cnt + 15u) / 16u;
    for (uint32_t g = g0; g < g1; g += 8u) {
        uint32_t ch, addr;
        ds41_grp_addr(base, g, ch, addr);
        const uint32_t ng = (g1 - g < 8u) ? (g1 - g) : 8u;
        noc_read_async(g_cfg.dram_coord[ch], addr, uint32_t(uintptr_t(buf + (g - g0) * 16u)), ng * 64u, ID_SYNC);
    }
    noc_wait_id(NOC0_BASE, ID_SYNC);
}

// Root: the k best of n values read through load(i0, cnt, buf) in pieces of 1,024 (score descending, then index ascending; index
// `pin` counts as the largest). Writes (value, index) to out in ascending index; returns min(k, n). Five passes over the values.
template<typename Load>
static uint32_t ds41_root_radix_topk(uint32_t n, uint32_t k, uint32_t pin, Load load, Ds41ScoreRow *out) {
    float *buf = (float *)TT_DS41_L1_ROOT_SCORES_ADDR;
    uint32_t *hist = (uint32_t *)(TT_DS41_L1_ROOT_SCORES_ADDR + 4096u);
    uint32_t prefix = 0u, pmask = 0u, need = k;
    if (n > k) {
        for (int32_t shift = 24; shift >= 0; shift -= 8) {
            for (uint32_t b = 0u; b < 256u; ++b) {
                hist[b] = 0u;
            }
            for (uint32_t i0 = 0u; i0 < n; i0 += 1024u) {
                const uint32_t cnt = (n - i0 < 1024u) ? (n - i0) : 1024u;
                load(i0, cnt, buf);
                for (uint32_t j = 0u; j < cnt; ++j) {
                    const uint32_t key = (i0 + j == pin) ? 0xFFFFFFFFu : ds41_fkey(buf[j]);
                    if ((key & pmask) == prefix) {
                        ++hist[(key >> uint32_t(shift)) & 255u];
                    }
                }
            }
            uint32_t acc = 0u, bin = 255u;
            while (acc + hist[bin] < need) {                                // the prefix holds at least `need` values
                acc += hist[bin];
                --bin;
            }
            need -= acc;
            prefix |= bin << uint32_t(shift);
            pmask |= 0xFFu << uint32_t(shift);
        }
    }
    uint32_t m = 0u;
    for (uint32_t i0 = 0u; i0 < n; i0 += 1024u) {
        const uint32_t cnt = (n - i0 < 1024u) ? (n - i0) : 1024u;
        load(i0, cnt, buf);
        for (uint32_t j = 0u; j < cnt; ++j) {
            const uint32_t key = (i0 + j == pin) ? 0xFFFFFFFFu : ds41_fkey(buf[j]);
            bool take = n <= k || key > prefix;
            if (!take && key == prefix && need > 0u) {
                take = true;
                --need;
            }
            if (take) {
                out[m++] = Ds41ScoreRow{buf[j], i0 + j};
            }
        }
    }
    return m;
}

// Root, the candidate source with more than TT_DS41_CAND_ROWS rows: this chip's block scores (best row of each 8-row block of its
// quarter) into its shard of cand_dram, gathered; the best TT_DS41_CAND_BLOCKS blocks of all n rows (the newest pinned) as bits at
// cmask_dram. Every chip computes the same bits from the same gathered values.
[[gnu::noinline]] static void ds41_root_cand_blocks(const Ds41AttnDesc &a, uint32_t n) {
    const uint32_t c = g_cfg.chip_idx;
    const uint32_t r0 = ds41_quarter_lo(n, c), r1 = ds41_quarter_lo(n, c + 1u);
    float *mx = (float *)(TT_DS41_L1_ROOT_SCORES_ADDR + 8192u);       // 128 block scores
    for (uint32_t i0 = 0u; i0 < r1 - r0; i0 += 1024u) {               // 1,024 rows = 128 blocks = 8 groups = one 512 B run
        const uint32_t cnt = (r1 - r0 - i0 < 1024u) ? (r1 - r0 - i0) : 1024u;
        float *buf = (float *)TT_DS41_L1_ROOT_SCORES_ADDR;
        ds41_root_load_vals(a.score_dram, i0, cnt, buf);
        const uint32_t nbk = (cnt + TT_DS41_CAND_BLOCK - 1u) / TT_DS41_CAND_BLOCK;
        for (uint32_t b = 0u; b < nbk; ++b) {
            float m = buf[b * TT_DS41_CAND_BLOCK];
            for (uint32_t r = b * TT_DS41_CAND_BLOCK + 1u; r < cnt && r < (b + 1u) * TT_DS41_CAND_BLOCK; ++r) {
                m = buf[r] > m ? buf[r] : m;
            }
            mx[b] = m;
        }
        uint32_t ch, addr;
        ds41_grp_addr(a.cand_dram + c * a.cand_sh, i0 / TT_DS41_CAND_BLOCK / 16u, ch, addr);
        noc_write_async(g_cfg.dram_coord[ch], addr, uint32_t(uintptr_t(mx)), ((nbk + 15u) / 16u) * 64u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
    }
    ds41_pf_ag8(a.cand_dram, a.cand_sh);
    const uint32_t nb = (n + TT_DS41_CAND_BLOCK - 1u) / TT_DS41_CAND_BLOCK;
    auto load = [&](uint32_t i0, uint32_t cnt, float *buf) {           // global blocks: each 16-block group lies in one chip's shard
        uint32_t rd = 0u;
        for (uint32_t g = i0 / 16u; g < (i0 + cnt + 15u) / 16u; ++g) {
            const uint32_t gb = g * 16u;
            uint32_t cc = 0u;
            while (cc + 1u < TT_DS41_CHIPS && gb >= ds41_quarter_lo(n, cc + 1u) / TT_DS41_CAND_BLOCK) {
                ++cc;
            }
            uint32_t ch, addr;
            ds41_grp_addr(a.cand_dram + cc * a.cand_sh, (gb - ds41_quarter_lo(n, cc) / TT_DS41_CAND_BLOCK) / 16u, ch, addr);
            if (++rd == 32u) {
                noc_wait_id(NOC0_BASE, ID_SYNC);
                rd = 1u;
            }
            noc_read_async(g_cfg.dram_coord[ch], addr, uint32_t(uintptr_t(buf + (g - i0 / 16u) * 16u)), 64u, ID_SYNC);
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
    };
    auto *sel = (Ds41ScoreRow *)TT_DS41_L1_ROOT_SEL_ADDR;                // 2,048 pairs = 16 KB
    const uint32_t m = ds41_root_radix_topk(nb, TT_DS41_CAND_BLOCKS, nb - 1u, load, sel);
    // Phase 2B: store the sorted ascending list of 2,048 candidate block IDs (8 KB fixed, works for 1M+ context and gives O(1) filters)
    uint32_t *cblks = (uint32_t *)(TT_DS41_L1_ROOT_SCORES_ADDR + 16384u);
    for (uint32_t i = 0u; i < TT_DS41_CAND_BLOCKS; ++i) {
        cblks[i] = (i < m) ? sel[i].row : 0xFFFFFFFFu;
    }
    FENCE_L1();
    noc_write_async(g_cfg.dram_coord[0], a.cmask_dram, uint32_t(uintptr_t(cblks)), TT_DS41_CAND_BLOCKS * 4u, ID_SYNC);
    noc_wait_id(NOC0_BASE, ID_SYNC);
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
    ds41_prof(DS41_PD_A1);

    // 2: Phase 3 parallel step 2 (100% bit-exact):
    //    - Helper 0 computes kv_norm + RoPE + BF16 -> ring_dram in parallel with Root's q_norm -> X_ACT;
    //    - When kv_src && ix_src && group completes (do_ixk), Helpers 1..16 compute 8 rows of ix_wk each (16x parallel, ~55 us vs ~920 us)
    //      from read-only state_dram + ag, contributing key[0..127] to Root before Root updates state_dram and writes ik_dram.
    const bool cmp_done = kv_src && (a.ratio == 1u || (a.pos & 1u) == 1u);
    const bool do_ixk = cmp_done && ix_src;
    const uint32_t n_a2 = do_ixk ? 17u : 1u;
    constexpr uint32_t kKeyL1 = TT_DS41_L1_ROOT_VEC_ADDR + (2816u + TT_DS41_HEAD_DIM) * 4u;
    ++g_round;
    seq = g_round;
    if (helper && g_cfg.helper_idx < n_a2) {
        const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR;
        if (g_cfg.helper_idx == 0u) {
            float *kv = (float *)TT_DS41_L1_W_STAGE_ADDR;
            for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                const float *g = ag + cc * kStep1 * 16u;
                for (uint32_t s = kWaQ; s < kWa; ++s) {
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        kv[cc * TT_DS41_KV_CHIP + (s - kWaQ) * 16u + l] = g[s * 16u + l];
                    }
                }
            }
            const float rk = ds41_rms_scale(kv, TT_DS41_HEAD_DIM, 1.0f / float(TT_DS41_HEAD_DIM), eps);
            const float *wkn = misc + TT_DS41_ATT_MISC_KVN;
            for (uint32_t i = 0u; i < TT_DS41_HEAD_DIM; ++i) {
                kv[i] = kv[i] * rk * wkn[i];
            }
            ds41_rope_tail(kv, cs, false);
            uint16_t *kvb = (uint16_t *)(TT_DS41_L1_W_STAGE_ADDR + 0x1000u);
            for (uint32_t i = 0u; i < TT_DS41_HEAD_DIM; ++i) {
                kvb[i] = q38_f32_to_bf16(kv[i]);
            }
            FENCE_L1();
            const uint32_t slot = a.pos % TT_DS41_WINDOW;
            noc_write_async(g_cfg.dram_coord[slot & 7u], a.ring_dram + (slot >> 3) * 1024u, TT_DS41_L1_W_STAGE_ADDR + 0x1000u, 1024u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            round_contribute(0u, 0u, 0u, 0u, seq);
        } else {
            const uint32_t k = g_cfg.helper_idx - 1u;                         // 0..15 -> 8 rows of ix_wk each
            float *ckv = (float *)(TT_DS41_L1_W_STAGE_ADDR + 0x0000u);
            float *csc = (float *)(TT_DS41_L1_W_STAGE_ADDR + 0x0800u);
            float *st = (float *)(TT_DS41_L1_W_STAGE_ADDR + 0x1000u);
            float *lat = (float *)(TT_DS41_L1_W_STAGE_ADDR + 0x3000u);
            uint16_t *wk = (uint16_t *)(TT_DS41_L1_W_STAGE_ADDR + 0x4000u);
            float *kout = (float *)(TT_DS41_L1_W_STAGE_ADDR + 0x6000u);
            if (a.ratio == 2u) {
                noc_read_async(g_cfg.dram_coord[0], a.state_dram, TT_DS41_L1_W_STAGE_ADDR + 0x1000u, TT_DS41_CMP_STATE_BYTES, ID_SYNC);
            }
            noc_read_async(g_cfg.dram_coord[0], a.ixk_dram + (k * 8u) * TT_DS41_HEAD_DIM * 2u, TT_DS41_L1_W_STAGE_ADDR + 0x4000u,
                           8u * TT_DS41_HEAD_DIM * 2u, ID_SYNC);
            const uint32_t ns = a.cmp_n;
            for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                const float *g = ag + cc * kStep1 * 16u;
                for (uint32_t s = 0u; s < ns; ++s) {
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        float *dst = (s < 8u) ? (ckv + cc * 128u + s * 16u + l) : (csc + cc * 128u + (s - 8u) * 16u + l);
                        *dst = g[(kWa + s) * 16u + l];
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
            round_contribute(TT_DS41_L1_W_STAGE_ADDR + 0x6000u, kKeyL1 + k * 32u, 32u, g_cfg.helper_idx, seq);
        }
        wait_round(seq);
    } else if (root) {
        const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR;
        float *qa = (float *)TT_DS41_L1_ROOT_VEC_ADDR;
        float *ckv = qa + TT_DS41_Q_LORA + TT_DS41_HEAD_DIM;
        float *csc = ckv + TT_DS41_HEAD_DIM;
        const uint32_t ns = kv_src ? a.cmp_n : 0u;
        for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
            const float *g = ag + cc * kStep1 * 16u;
            for (uint32_t s = 0u; s < kWaQ; ++s) {
                for (uint32_t l = 0u; l < 16u; ++l) {
                    qa[cc * TT_DS41_Q_LORA_CHIP + s * 16u + l] = g[s * 16u + l];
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
        if (kv_src && !do_ixk) {
            ds41_attn_compress_root(a, ckv, csc);
        } else if (do_ixk) {
            // Compute lat + write ckv_dram in parallel with helpers' ix_wk; hold state_dram write until round_collect finishes
            float *lat = (float *)TT_DS41_L1_ROOT_VEC_ADDR + 2816u;
            if (a.ratio == 2u) {
                float *st = (float *)TT_DS41_L1_ROOT_STATE_ADDR;
                noc_read_async(g_cfg.dram_coord[0], a.state_dram, TT_DS41_L1_ROOT_STATE_ADDR, TT_DS41_CMP_STATE_BYTES, ID_SYNC);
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
            const float *cs_g = misc + TT_DS41_ATT_MISC_CSG;
            ds41_rope_tail(lat, cs_g, false);
            uint16_t *lb = (uint16_t *)TT_DS41_L1_ATT_OUT_ADDR;
            for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                lb[d] = q38_f32_to_bf16(lat[d]);
            }
            FENCE_L1();
            const uint32_t row = a.pos / a.ratio;
            noc_write_async(g_cfg.dram_coord[row & 7u], a.ckv_dram + (row >> 3) * 1024u, TT_DS41_L1_ATT_OUT_ADDR, 1024u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        round_collect(n_a2, seq);
        if (do_ixk) {
            if (a.ratio == 2u) {
                FENCE_L1();
                noc_write_async(g_cfg.dram_coord[0], a.state_dram, TT_DS41_L1_ROOT_STATE_ADDR, TT_DS41_CMP_STATE_BYTES, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
            float *key = (float *)kKeyL1;
            const float rk = ds41_rms_scale(key, TT_DS41_INDEX_DIM, 1.0f / float(TT_DS41_INDEX_DIM), eps);
            const float *kn = misc + TT_DS41_ATT_MISC_IXKN;
            for (uint32_t i = 0u; i < TT_DS41_INDEX_DIM; ++i) {
                key[i] = key[i] * rk * kn[i];
            }
            ds41_rope_tail128(key, misc + TT_DS41_ATT_MISC_CSG);
            uint16_t *kb = (uint16_t *)TT_DS41_L1_ATT_OUT_ADDR;
            for (uint32_t i = 0u; i < TT_DS41_INDEX_DIM; ++i) {
                kb[i] = q38_f32_to_bf16(key[i]);
            }
            FENCE_L1();
            const uint32_t row = a.pos / a.ratio;
            noc_write_async(g_cfg.dram_coord[row & 7u], a.ik_dram + (row >> 3) * 256u, TT_DS41_L1_ATT_OUT_ADDR, 256u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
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
    ds41_prof(DS41_PD_A2);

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
    ds41_prof(DS41_PD_A3);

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
        ds41_prof(DS41_PD_A3B_Q);
        // D4a-1: quarters on 128-row multiples; the scores to DRAM; the root's radix top-512 (no row cap); layer 20's candidate blocks
        const uint32_t r0 = ds41_quarter_lo(n_cmp, c), r1 = ds41_quarter_lo(n_cmp, c + 1u);
        const uint32_t nblk = (r1 - r0 + 15u) / 16u;
        const bool cand_src = (a.flags & TT_DS41_ATT_CAND_SOURCE) != 0u && n_cmp > TT_DS41_CAND_ROWS;
        const bool cand_flt = (a.flags & TT_DS41_ATT_CAND_FILTER) != 0u && n_cmp > TT_DS41_CAND_ROWS;
        ++g_round;
        seq = g_round;
        if (helper) {
            // Phase 1-B / 2B: FPU BF16 HiFi2 indexer scoring on BF16 ik_dram (256 B/row); when cand_flt, each chip scores only its
            // 512 sorted candidate blocks (4,096 rows = 128 batches = O(1) even at 1M context, bit-identical to bitmask scan).
            constexpr uint32_t kQs = TT_DS41_L1_W_STAGE_ADDR;                   // 8 KB: 2 BF16 strips [16][128]
            constexpr uint32_t kQr = TT_DS41_L1_W_STAGE_ADDR + 0x2000u;         // 512 B: temp RoPE row
            constexpr uint32_t kKx = TT_DS41_L1_W_STAGE_ADDR + 0x4000u;         // 8 KB: [4][8][8][16] BF16 keys
            constexpr uint32_t kRaw = TT_DS41_L1_W_STAGE_ADDR + 0x8000u;        // 8 KB: [32][128] BF16 raw keys
            constexpr uint32_t kS0 = TT_DS41_L1_GEN_SCRATCH_ADDR;               // 2 KB: [32][16] F32 heads 0..15
            constexpr uint32_t kS1 = TT_DS41_L1_GEN_SCRATCH_ADDR + 2048u;       // 2 KB: [32][16] F32 heads 16..31
            const float *qs = (const float *)TT_DS41_L1_ATT_IXQ_AG_ADDR;
            float *qr = (float *)kQr;
            uint16_t *qst = (uint16_t *)kQs;
            for (uint32_t hh = 0u; hh < TT_DS41_INDEX_HEADS; ++hh) {
                for (uint32_t d = 0u; d < TT_DS41_INDEX_DIM; ++d) {
                    qr[d] = qs[hh * TT_DS41_INDEX_DIM + d];
                }
                ds41_rope_tail128(qr, cs);
                uint16_t *st = qst + (hh >> 4) * (16u * TT_DS41_INDEX_DIM);
                const uint32_t row = hh & 15u;
                for (uint32_t d = 0u; d < TT_DS41_INDEX_DIM; ++d) {
                    st[ds41_bf16_strip_idx(row, d)] = q38_f32_to_bf16(qr[d]);
                }
            }
            FENCE_L1();
            const float *w = misc + TT_DS41_ATT_MISC_W;
            const uint32_t *cblks = (const uint32_t *)TT_DS41_L1_ATT_CMASK_ADDR;
            if (cand_flt) {                                                    // layer 20's 2,048 sorted candidate block IDs (8 KB)
                noc_read_async(g_cfg.dram_coord[0], a.cmask_dram, TT_DS41_L1_ATT_CMASK_ADDR, TT_DS41_CAND_BLOCKS * 4u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(TT_Q38_WFMT_BF16, TT_DS41_INDEX_DIM / 16u, kKx, true, false);
            float *sc = (float *)TT_DS41_L1_ATT_PART_ADDR;                     // 32 scores (2 blocks of 16)
            const uint32_t *raw32 = (const uint32_t *)kRaw;
            uint16_t *kx = (uint16_t *)kKx;
            const float *s0 = (const float *)kS0, *s1 = (const float *)kS1;
            const uint32_t nblk_use = cand_flt ? 256u : nblk;                  // cand_flt: 512 blocks/chip = 4,096 rows = 256 groups of 16
            for (uint32_t b = 2u * g_cfg.helper_idx; b < nblk_use; b += 2u * g_cfg.num_helpers) {
                uint32_t nr, nb_here, keep = 0u;
                if (cand_flt) {
                    nr = 32u;
                    nb_here = 2u;
                    const uint32_t j0 = c * 512u + b * 2u;
                    for (uint32_t i = 0u; i < 32u; ++i) {
                        const uint32_t blk = cblks[j0 + (i >> 3)];
                        const uint32_t r = blk * TT_DS41_CAND_BLOCK + (i & 7u);
                        if (blk != 0xFFFFFFFFu && r < n_cmp) {
                            keep |= 1u << i;
                            noc_read_async(g_cfg.dram_coord[r & 7u], a.ik_dram + (r >> 3) * 256u, kRaw + i * 256u, 256u, ID_SYNC);
                        }
                    }
                } else {
                    const uint32_t rb = r0 + b * 16u;
                    nr = (r1 - rb < 32u) ? (r1 - rb) : 32u;
                    nb_here = (b + 1u < nblk) ? 2u : 1u;
                    for (uint32_t i = 0u; i < nr; ++i) {
                        const uint32_t r = rb + i;
                        keep |= 1u << i;
                        noc_read_async(g_cfg.dram_coord[r & 7u], a.ik_dram + (r >> 3) * 256u, kRaw + i * 256u, 256u, ID_SYNC);
                    }
                }
                if (keep == 0u) {
                    for (uint32_t i = 0u; i < nb_here * 16u; ++i) {
                        sc[i] = TT_DS41_ATTN_NEG_INF;
                    }
                } else {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    const uint32_t ng = (nr + 7u) >> 3;
                    for (uint32_t i = 0u; i < ng * 8u; ++i) {
                        const bool on = (keep >> i) & 1u;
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
                    mvmul_strip_groups<true>(kQs, kKx, 8u * 256u, kS0, 512u, 8u, TT_Q38_WFMT_BF16, nr);
                    mvmul_strip_groups<true>(kQs + 4096u, kKx, 8u * 256u, kS1, 512u, 8u, TT_Q38_WFMT_BF16, nr);
                    for (uint32_t i = 0u; i < nb_here * 16u; ++i) {
                        if (!((keep >> i) & 1u)) {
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
                }
                FENCE_L1();
                for (uint32_t u = 0u; u < nb_here; ++u) {
                    uint32_t ch, addr;
                    ds41_grp_addr(a.score_dram, b + u, ch, addr);
                    noc_write_async(g_cfg.dram_coord[ch], addr, TT_DS41_L1_ATT_PART_ADDR + u * 64u, 64u, ID_SYNC);
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
            round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
            wait_round(seq);
        } else if (root) {
            round_collect(g_cfg.num_helpers, seq);
            ds41_prof(DS41_PD_A3B_SCORE);
            if (cand_src) {
                ds41_root_cand_blocks(a, n_cmp);
            }
            ds41_prof(DS41_PD_A3B_CAND);
            auto *pairs = (Ds41ScoreRow *)TT_DS41_L1_ATT_PAIRS_AG_ADDR + c * TT_DS41_INDEX_TOPK;   // this chip's slot of the gather
            auto load = [&](uint32_t i0, uint32_t cnt, float *buf) { ds41_root_load_vals(a.score_dram, i0, cnt, buf); };
            if (cand_flt) {
                uint32_t *cblks = (uint32_t *)(TT_DS41_L1_ROOT_SCORES_ADDR + 0x8000u);
                noc_read_async(g_cfg.dram_coord[0], a.cmask_dram, uint32_t(uintptr_t(cblks)), TT_DS41_CAND_BLOCKS * 4u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                const uint32_t m = ds41_root_radix_topk(4096u, TT_DS41_INDEX_TOPK, 0xFFFFFFFFu, load, pairs);
                for (uint32_t i = 0u; i < TT_DS41_INDEX_TOPK; ++i) {
                    if (i < m) {
                        const uint32_t k = pairs[i].row;
                        const uint32_t blk = cblks[c * 512u + (k >> 3)];
                        const uint32_t grow = blk * TT_DS41_CAND_BLOCK + (k & 7u);
                        pairs[i] = (blk != 0xFFFFFFFFu && grow < n_cmp) ? Ds41ScoreRow{pairs[i].score, grow}
                                                                        : Ds41ScoreRow{TT_DS41_ATTN_NEG_INF, 0xFFFFFFFFu};
                    } else {
                        pairs[i] = Ds41ScoreRow{TT_DS41_ATTN_NEG_INF, 0xFFFFFFFFu};
                    }
                }
            } else {
                const uint32_t m = ds41_root_radix_topk(r1 - r0, TT_DS41_INDEX_TOPK, 0xFFFFFFFFu, load, pairs);
                for (uint32_t i = 0u; i < TT_DS41_INDEX_TOPK; ++i) {
                    pairs[i] = (i < m) ? Ds41ScoreRow{pairs[i].score, r0 + pairs[i].row} : Ds41ScoreRow{TT_DS41_ATTN_NEG_INF, 0xFFFFFFFFu};
                }
            }
            ds41_prof(DS41_PD_A3B_RADIX);
            round_release(seq);
        } else {
            wait_round(seq);
        }
        ++g_round;
        seq = g_round;
        if (root) {
            bm_ring_ag_prime(TT_DS41_L1_ATT_PAIRS_AG_ADDR, 4096u);
            bm_ag_and_mcast_root(TT_DS41_L1_ATT_PAIRS_AG_ADDR, 4096u);
            ds41_prof(DS41_PD_A3B_AG);
            ds41_attn_select_root(n_cmp, true);
            ds41_prof(DS41_PD_A3B_MERGE);
            round_release(seq);
        } else {
            wait_round(seq);
        }
    }

    // 4 + 5 (Phase 1-A): MQA-shared FPU attention over all 16 local Q heads at once (1 KV head shared -> 16x fewer KV reads,
    //       FPU QK & PV via mvmul_strip_groups<true>, single-pass exact softmax + sink):
    //       4p: 32 helpers pack Q_strip[16][512] BF16 (RoPE on t >= 28), 16 KB mcast;
    //       4a: up to 80 helpers (8 KV rows each) compute FPU QK -> S[<=640][16] FP32, mcast;
    //       4b: 16 helpers (1 per head) compute exact global softmax + sink -> P[16][640] BF16 + rden[16], mcast;
    //       4c: 8 dim-slices x n_pv_blk (<= 5) chunks of 128 KV rows (k_tiles = 8) compute FPU PV -> 4 KB partials;
    //       4d: 8 helpers (64 dims each; slice 7 = the 64 RoPE dims) sum partials, scale by rden, inv-RoPE, BF16 -> root X_ACT.
    constexpr float kScale = 0.044194173824159216f;                          // 512 ^ -0.5
    const uint32_t nw_cnt = (a.pos + 1u < TT_DS41_WINDOW) ? (a.pos + 1u) : TT_DS41_WINDOW;
    const volatile uint32_t *tk = ds41_att_topk();
    const uint32_t nk_cnt = compressed ? tk[0] : 0u;
    const uint32_t n_tot = nw_cnt + nk_cnt;
    const uint32_t n_kc = (n_tot + 7u) / 8u;
    const uint32_t n_pv_blk = (n_tot + 127u) / 128u;
    uint32_t *slots = (uint32_t *)TT_DS41_L1_ATT_OUT_ADDR;                   // private helper L1 (512 B, zero stack)
    if (helper) {
        (void)ds41_window_slots(a.pos, slots);
    }

    // 4p: Q_strip [16 heads][512] BF16 (32 K-tiles, 16 KB)
    ++g_round;
    seq = g_round;
    if (helper && g_cfg.helper_idx < 32u) {
        const uint32_t t = g_cfg.helper_idx;
        const float *qs = (const float *)TT_BM_L1_SUB_BUF_ADDR;
        uint16_t *tile = (uint16_t *)TT_DS41_L1_GEN_SCRATCH_ADDR;
        for (uint32_t row = 0u; row < TT_DS41_HEADS_CHIP; ++row) {
            float v[16];
            const float *src = qs + row * TT_DS41_HEAD_DIM + t * 16u;
            for (uint32_t i = 0u; i < 16u; ++i) {
                v[i] = src[i];
            }
            if (t >= 28u) {                                                  // last 64 dims: RoPE pairs stay within each K-tile
                const float *cst = cs + (t - 28u) * 16u;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const float a0 = v[2u * j], b0 = v[2u * j + 1u];
                    const float cc = cst[2u * j], ss = cst[2u * j + 1u];
                    v[2u * j] = a0 * cc - b0 * ss;
                    v[2u * j + 1u] = a0 * ss + b0 * cc;
                }
            }
            for (uint32_t i = 0u; i < 16u; ++i) {
                tile[(i >> 1) * 32u + (i & 1u) * 16u + row] = q38_f32_to_bf16(v[i]);
            }
        }
        round_contribute(TT_DS41_L1_GEN_SCRATCH_ADDR, TT_DS41_L1_ATT_QSTRIP_ADDR + t * 512u, 512u, t, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(32u, seq);
        mcast_all_src_dst(TT_DS41_L1_ATT_QSTRIP_ADDR, TT_DS41_L1_ATT_QSTRIP_ADDR, 16384u);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 4a: FPU QK (n_kc <= 80 helpers, 8 KV rows each)
    ++g_round;
    seq = g_round;
    if (helper && g_cfg.helper_idx < n_kc) {
        const uint32_t hh = g_cfg.helper_idx, r0 = hh * 8u;
        const uint32_t cn = (n_tot - r0 < 8u) ? (n_tot - r0) : 8u;
        for (uint32_t j = 0u; j < cn; ++j) {
            const uint32_t idx = r0 + j;
            uint32_t ch, addr;
            if (idx < nw_cnt) {
                ch = slots[idx] & 7u;
                addr = a.ring_dram + (slots[idx] >> 3) * 1024u;
            } else {
                const uint32_t r = tk[1u + idx - nw_cnt];
                ch = r & 7u;
                addr = a.ckv_dram + (r >> 3) * 1024u;
            }
            noc_read_async(g_cfg.dram_coord[ch], addr, TT_DS41_L1_W_STAGE_ADDR + j * 1024u, 1024u, ID_SYNC);
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        constexpr uint32_t kKx = TT_DS41_L1_W_STAGE_ADDR + 0x4000u;          // 8 KB: [32 kt][8 rows][16] BF16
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
        mvmul_strip_groups<true>(TT_DS41_L1_ATT_QSTRIP_ADDR, kKx, 32u * 256u, TT_DS41_L1_GEN_SCRATCH_ADDR, 512u, 32u,
                                 TT_Q38_WFMT_BF16, cn);
        round_contribute(TT_DS41_L1_GEN_SCRATCH_ADDR, TT_DS41_L1_ATT_SCORES_ADDR + hh * 512u, 512u, hh, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(n_kc, seq);
        mcast_all_src_dst(TT_DS41_L1_ATT_SCORES_ADDR, TT_DS41_L1_ATT_SCORES_ADDR, n_kc * 512u);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 4b: Exact global softmax + sink (16 helpers, 1 per head) -> P[16][640] BF16 + rden[16]
    ++g_round;
    seq = g_round;
    if (helper && g_cfg.helper_idx < TT_DS41_HEADS_CHIP) {
        const uint32_t hh = g_cfg.helper_idx;
        const float *sc_all = (const float *)TT_DS41_L1_ATT_SCORES_ADDR;
        const float sink = misc[TT_DS41_ATT_MISC_SINK + c * TT_DS41_HEADS_CHIP + hh];
        float *sv = (float *)TT_DS41_L1_W_STAGE_ADDR;                        // <= 640 floats (L1, zero stack)
        float m = sink;
        for (uint32_t r = 0u; r < n_tot; ++r) {
            const float v = sc_all[r * 16u + hh] * kScale;
            sv[r] = v;
            m = v > m ? v : m;
        }
        float den = q38_expf(sink - m);
        constexpr uint32_t kPout = TT_DS41_L1_W_STAGE_ADDR + 0x2000u;        // 1,344 B slot
        uint16_t *pr = (uint16_t *)kPout;
        for (uint32_t r = 0u; r < n_tot; ++r) {
            const uint16_t pb = q38_f32_to_bf16(q38_expf(sv[r] - m));
            pr[r] = pb;
            den = den + q38_bf16_to_f32(pb);
        }
        const uint32_t n_pad = n_pv_blk * 128u;
        for (uint32_t r = n_tot; r < n_pad; ++r) {
            pr[r] = 0u;
        }
        *(float *)(kPout + 1280u) = q38_recipf(den);
        round_contribute(kPout, TT_DS41_L1_ATT_P_ADDR + hh * 1344u, 1344u, hh, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(TT_DS41_HEADS_CHIP, seq);
        mcast_all_src_dst(TT_DS41_L1_ATT_P_ADDR, TT_DS41_L1_ATT_P_ADDR, TT_DS41_HEADS_CHIP * 1344u);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 4c: Phase 3 FPU PV (16 dim-slices x n_pv_blk <= 80 helpers, 128 KV rows x 32 dims = 2 strips each, k_tiles = 8 -> 2x parallel vs 40 helpers)
    ++g_round;
    seq = g_round;
    if (helper && g_cfg.helper_idx < 16u * n_pv_blk) {
        const uint32_t hh = g_cfg.helper_idx, sl16 = hh / n_pv_blk, blk = hh % n_pv_blk;
        const uint32_t r0 = blk * 128u, cn = (n_tot - r0 < 128u) ? (n_tot - r0) : 128u;
        uint32_t rd = 0u;
        for (uint32_t k = 0u; k < cn; ++k) {
            const uint32_t idx = r0 + k;
            uint32_t ch, addr;
            if (idx < nw_cnt) {
                ch = slots[idx] & 7u;
                addr = a.ring_dram + (slots[idx] >> 3) * 1024u + sl16 * 64u;
            } else {
                const uint32_t r = tk[1u + idx - nw_cnt];
                ch = r & 7u;
                addr = a.ckv_dram + (r >> 3) * 1024u + sl16 * 64u;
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
        constexpr uint32_t kPx = TT_DS41_L1_W_STAGE_ADDR + 0x10000u;         // 4 KB: [2][8][8][16] BF16
        constexpr uint32_t kVt = TT_DS41_L1_W_STAGE_ADDR + 0x12000u;         // 8 KB: 2 strips x 8 kt x 512 B
        uint16_t *px = (uint16_t *)kPx;
        for (uint32_t hd = 0u; hd < TT_DS41_HEADS_CHIP; ++hd) {
            const uint16_t *pr = (const uint16_t *)(TT_DS41_L1_ATT_P_ADDR + hd * 1344u) + r0;
            for (uint32_t kt = 0u; kt < 8u; ++kt) {
                uint32_t *dst = (uint32_t *)(px + (((hd >> 3) * 8u + kt) * 8u + (hd & 7u)) * 16u);
                const uint32_t *src = (const uint32_t *)(pr + kt * 16u);
                for (uint32_t w = 0u; w < 8u; ++w) {
                    dst[w] = src[w];
                }
            }
        }
        const uint16_t *vraw = (const uint16_t *)TT_DS41_L1_W_STAGE_ADDR;    // [128 rows][32 dims]
        uint16_t *vt = (uint16_t *)kVt;
        for (uint32_t d = 0u; d < 2u; ++d) {
            uint16_t *vs = vt + d * (8u * 256u);
            for (uint32_t k = 0u; k < 128u; ++k) {
                const uint32_t *src = (const uint32_t *)(vraw + k * 32u + d * 16u);
                uint32_t *dst = (uint32_t *)(vs + (k >> 4) * 256u + ((k & 15u) >> 1) * 32u + (k & 1u) * 16u);
                for (uint32_t w = 0u; w < 8u; ++w) {
                    dst[w] = src[w];
                }
            }
        }
        FENCE_L1();
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
        mvmul_setup(TT_Q38_WFMT_BF16, 8u, kPx, true, false);
        for (uint32_t d = 0u; d < 2u; ++d) {
            mvmul_strip_groups<true>(kVt + d * 4096u, kPx, 8u * 256u, TT_DS41_L1_GEN_SCRATCH_ADDR + d * 1024u, 512u, 8u,
                                     TT_Q38_WFMT_BF16, TT_DS41_HEADS_CHIP);
        }
        round_contribute(TT_DS41_L1_GEN_SCRATCH_ADDR, TT_DS41_L1_ATT_PVPART_ADDR + (sl16 * 5u + blk) * 2048u, 2048u, hh, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(16u * n_pv_blk, seq);
        round_release(seq);
    } else {
        wait_round(seq);
    }
    ds41_prof(DS41_PD_A4);

    // 4d (Step 5): 32 helpers (16 dims = 1 strip each; h = 28..31 hold the 64 RoPE dims, 8 pairs each) reduce PV partials,
    //    scale by rden, inv-RoPE, BF16 -> root X_ACT (4x more parallelism than 8 helpers; bit-identical).
    ++g_round;
    seq = g_round;
    if (helper && g_cfg.helper_idx < 32u) {
        const uint32_t h32 = g_cfg.helper_idx, sl16 = h32 >> 1, d = h32 & 1u;
        for (uint32_t blk = 0u; blk < n_pv_blk; ++blk) {
            noc_read_async(g_cfg.root_noc0, TT_DS41_L1_ATT_PVPART_ADDR + (sl16 * 5u + blk) * 2048u + d * 1024u,
                           TT_DS41_L1_W_STAGE_ADDR + blk * 1024u, 1024u, ID_SYNC);
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        const float *pv = (const float *)TT_DS41_L1_W_STAGE_ADDR;            // [n_pv_blk][16 heads][16 dims] F32
        uint16_t *ob_all = (uint16_t *)TT_DS41_L1_GEN_SCRATCH_ADDR;          // 512 B: [16 heads][16 dims] BF16
        for (uint32_t hd = 0u; hd < TT_DS41_HEADS_CHIP; ++hd) {
            const float rden = *(const float *)(TT_DS41_L1_ATT_P_ADDR + hd * 1344u + 1280u);
            float ov[16];
            for (uint32_t e = 0u; e < 16u; ++e) {
                float acc = pv[hd * 16u + e];
                for (uint32_t blk = 1u; blk < n_pv_blk; ++blk) {
                    acc = acc + pv[blk * 256u + hd * 16u + e];
                }
                ov[e] = acc * rden;
            }
            if (h32 >= 28u) {                                                // dims [448..511]: 8 RoPE pairs inside this 16-dim strip
                const float *cst = cs + (h32 - 28u) * 16u;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const float a0 = ov[2u * i], b0 = ov[2u * i + 1u];
                    const float cc = cst[2u * i], ss = -cst[2u * i + 1u];
                    ov[2u * i] = a0 * cc - b0 * ss;
                    ov[2u * i + 1u] = a0 * ss + b0 * cc;
                }
            }
            uint16_t *ob = ob_all + hd * 16u;
            for (uint32_t e = 0u; e < 16u; ++e) {
                ob[e] = q38_f32_to_bf16(ov[e]);
            }
        }
        FENCE_L1();
        for (uint32_t hd = 0u; hd < TT_DS41_HEADS_CHIP; ++hd) {
            noc_write_async(g_cfg.root_noc0, TT_BM_L1_X_ACT_ADDR + hd * 1024u + h32 * 32u,
                            TT_DS41_L1_GEN_SCRATCH_ADDR + hd * 32u, 32u, ID_SYNC);
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        round_contribute(0u, 0u, 0u, h32, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(32u, seq);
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
    ds41_prof(DS41_PD_A5);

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
    ds41_prof(DS41_PD_A6);

    // 7 (Phase 1-D): 64 helpers convert 128 FP32 each -> BF16 X_ACT (16 KB mcast; avoids 112x duplicate 8,192-val conversion).
    ++g_round;
    seq = g_round;
    if (helper && g_cfg.helper_idx < 64u) {
        const uint32_t hh = g_cfg.helper_idx;
        const float *src = (const float *)TT_BM_L1_SUB_BUF_ADDR + hh * 128u;
        uint16_t *dst = (uint16_t *)TT_DS41_L1_GEN_SCRATCH_ADDR;
        for (uint32_t i = 0u; i < 128u; ++i) {
            dst[i] = q38_f32_to_bf16(src[i]);
        }
        round_contribute(TT_DS41_L1_GEN_SCRATCH_ADDR, TT_BM_L1_X_ACT_ADDR + hh * 256u, 256u, hh, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(64u, seq);
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, TT_DS41_O_GROUPS * TT_DS41_O_LORA * 2u);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 8: wo_b, gathered -> y [chip][80][16].
    ++g_round;
    seq = g_round;
    constexpr uint32_t kOb = TT_DS41_DIM_CHIP / 16u;
    constexpr uint32_t kObStride = kOb * 64u;
    if (helper) {
        ds41_mv_helpers(a.wob_dram, TT_DS41_O_GROUPS * TT_DS41_O_LORA, kOb, TT_Q38_WFMT_BFP8, a.wob_sb, TT_BM_L1_X_ACT_ADDR,
                        TT_BM_L1_X_ACT_ADDR, kOb, TT_BM_L1_SUB_BUF_ADDR + c * kObStride);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, kObStride, seq);
    } else {
        wait_round(seq);
    }
    ds41_prof(DS41_PD_A78);
}
