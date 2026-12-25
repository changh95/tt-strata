// tt-strata Q-D D3-3e: DeepSeek's MoE on the device (docs/tt/deepseek-lab.md "D3-0", "D3-3e"). One call is one layer's FFN for one
// token (R = 1), X_ACT = the normed input (BF16 [5120]):
//   M1  the router (BF16, all 384 rows on every chip, so every chip routes alike) and the shared expert's w1 / w3 (BFP8, this
//       chip's 576 rows each), local;
//   M2  root: s = sqrt(softplus(logit)), the top 6 of s + bias, the weights; each pick's slot from the layer's slot table (a MISS
//       is left to the CPU lane, D3-4; here it contributes nothing); the picks multicast;
//   M3  the resident picks' w1 / w3 (BFP4, the chip's quarter of each expert: 72 strips), local;
//   M4  root: clamped SwiGLU of each pick (times its weight) and of the shared expert -> BF16, gathered across chips;
//   M5  every helper lays the 7 vectors out whole in X_ACT; helper s < 80 runs down strip s of each resident pick (BFP4) in
//       ascending expert id, then the shared expert's (BFP8), summing in FP32 in that order; gathered: y.
// Expert storage, a chip and layer: slot q's w1 / w3 strip t (0..71) on channel t & 7 at gu_dram + (q * 9 + (t >> 3)) * gu_sb;
// its w2 strip s (0..79) on channel s & 7 at dn_dram + (q * 10 + (s >> 3)) * dn_sb. Included inside namespace ds41bm.
#pragma once

#include "ds41_desc.h"

#include "ds41_moe_math.h"


// One strip matvec (R = 1) from DRAM into out_l1 (16 FP32), the setup switched as needed. Helpers.
static inline void ds41_mv_one(uint32_t ch, uint32_t addr, uint32_t sb, uint32_t wfmt, uint32_t k, uint32_t x, uint32_t out_l1,
                               uint32_t &cur_fmt, uint32_t &cur_x) {
    if (wfmt != cur_fmt || x != cur_x) {
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
        mvmul_setup(wfmt, k / 16u, x, true, true);
        cur_fmt = wfmt;
        cur_x = x;
    }
    noc_read_async(g_cfg.dram_coord[ch], addr, TT_DS41_L1_W_STAGE_ADDR, sb, 0u);
    noc_wait_id(NOC0_BASE, 0u);
    if (wfmt == TT_Q38_WFMT_BFP4) {                                       // BFP4 LoFi; BFP8 and BF16 HiFi2
        mvmul_strip_groups<false>(TT_DS41_L1_W_STAGE_ADDR, x, k * 2u, out_l1, 64u, k / 16u, wfmt, 1u);
    } else {
        mvmul_strip_groups<true>(TT_DS41_L1_W_STAGE_ADDR, x, k * 2u, out_l1, 64u, k / 16u, wfmt, 1u);
    }
}

// D5-2: one strip of a helper's list: DRAM channel and address, bytes, format, the activation it multiplies, its 16 FP32 out.
struct Ds41MvTask {
    uint32_t ch, addr, sb, wfmt, x, out_l1;
};

// D5-2: a helper's strips in order through both staging slots (strip i + 2 read while strip i multiplies, as ds41_mv_helpers), the
// setup switched when the format or the activation changes (K fixed). Each strip is the same op as ds41_mv_one; its output is
// complete when the call returns.
[[gnu::noinline]] static void ds41_mv_list(const Ds41MvTask *t, uint32_t n, uint32_t k, uint32_t &cur_fmt, uint32_t &cur_x) {
    for (uint32_t i = 0u; i < 2u && i < n; ++i) {
        noc_read_async(g_cfg.dram_coord[t[i].ch], t[i].addr, TT_DS41_L1_W_STAGE_ADDR + i * TT_DS41_W_SLOT_STRIDE, t[i].sb, i);
    }
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t slot = i & 1u;
        if (t[i].wfmt != cur_fmt || t[i].x != cur_x) {
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(t[i].wfmt, k / 16u, t[i].x, true, true);
            cur_fmt = t[i].wfmt;
            cur_x = t[i].x;
        }
        noc_wait_id(NOC0_BASE, slot);
        const uint32_t stage = TT_DS41_L1_W_STAGE_ADDR + slot * TT_DS41_W_SLOT_STRIDE;
        uint32_t nc = 0u, na = 0u, nb = 0u;
        if (i + 2u < n) {
            nc = g_cfg.dram_coord[t[i + 2u].ch];
            na = t[i + 2u].addr;
            nb = t[i + 2u].sb;
        }
        if (t[i].wfmt == TT_Q38_WFMT_BFP4) {                                  // BFP4 LoFi; BFP8 and BF16 HiFi2 (as ds41_mv_one)
            mvmul_strip_groups<false>(stage, t[i].x, k * 2u, t[i].out_l1, 64u, k / 16u, t[i].wfmt, 1u, nc, na, nb, slot);
        } else {
            mvmul_strip_groups<true>(stage, t[i].x, k * 2u, t[i].out_l1, 64u, k / 16u, t[i].wfmt, 1u, nc, na, nb, slot);
        }
    }
}

// The CPU lane (D3-4): with lane_rec != 0, a token whose picks include experts the device does not hold has chip 0's root write a
// record to lane_rec (DRAM channel 0): [tag, layer, n_miss, ids[6], weights[6] (floats)] in 64 B after x (the MoE input, BF16
// [5120]) at lane_rec + 64; the host computes the missed experts from the pack's codes and writes each chip's 1,280-value slice of
// their sum into its root's TT_DS41_L1_LANE_P3_ADDR, then `tag` into TT_DS41_L1_LANE_SEQ_ADDR. Every root adds that slice to its
// down sums after the shared expert (the device sums resident picks, shared, then the lane).
// Phase 3: write `bytes` from L1 `src` to pinned device-writable host mailbox at PCIe IOVA `dst` (non-posted NoC writes to
// TT_BM_PCIE_COORD, restoring NOC_RET_ADDR_MID = 0; exact silicon-proven sequence of qwen38_bm_moe.h:766).
[[gnu::noinline, gnu::optimize("Os")]] static void ds41_lane_pcie_write(uint64_t dst, uint32_t src, uint32_t bytes) {
    auto *b = (volatile uint32_t *)(NOC0_BASE + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET);
    FENCE_L1();
    while (bytes != 0u) {
        const uint32_t len = (bytes < 16384u) ? bytes : 16384u;
        while (b[NOC_CMD_CTRL >> 2]) {
        }
        b[NOC_TARG_ADDR_LO >> 2] = src;
        b[NOC_RET_ADDR_LO >> 2] = uint32_t(dst);
        b[NOC_RET_ADDR_MID >> 2] = uint32_t(dst >> 32);
        b[NOC_RET_ADDR_HI >> 2] = TT_BM_PCIE_COORD;
        b[NOC_PACKET_TAG >> 2] = ID_SYNC << 10;
        b[NOC_AT_LEN_BE >> 2] = len;
        b[NOC_CMD_CTRL >> 2] = 1u;
        src += len;
        dst += len;
        bytes -= len;
    }
    while (b[NOC_CMD_CTRL >> 2]) {
    }
    b[NOC_RET_ADDR_MID >> 2] = 0u;
}

[[gnu::noinline, gnu::optimize("Os")]] static void ds41_moe_layer(const Ds41MoeDesc &m, const float *bias, uint32_t lane_rec = 0u, uint32_t lane_tag = 0u,
                           uint32_t layer = 0u, uint64_t lane_host = 0ull) {
    const bool helper = !g_cfg.is_lead;
    const bool root = g_cfg.core_idx == 0u;
    const uint32_t c = g_cfg.chip_idx;
    constexpr uint32_t kRtr = TT_DS41_EXPERTS / 16u;                  // 24
    constexpr uint32_t kShGu = TT_DS41_MOE_GU_STRIPS;                 // 72

    // M1: router (D5-2: helpers apply sqrt(softplus(logit)) in parallel) + shared w1 / w3 -> root SUB_BUF strips [0, 24) and [24, 96).
    ++g_round;
    uint32_t seq = g_round;
    if (helper) {
        const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
        uint32_t cur_fmt = 0xFFFFFFFFu, cur_x = 0xFFFFFFFFu;
        uint32_t wr_infl = 0u, i = 0u;
        for (uint32_t j = h; j < kRtr + kShGu; j += nh, ++i) {
            const uint32_t out_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + (i & 7u) * 64u;
            if (wr_infl == 8u) {
                noc_wait_id(NOC0_BASE, ID_SYNC);
                wr_infl = 0u;
            }
            if (j < kRtr) {
                ds41_mv_one(j & 7u, m.rtr_dram + (j >> 3) * m.rtr_sb, m.rtr_sb, TT_Q38_WFMT_BF16, TT_DS41_DIM,
                            TT_BM_L1_X_ACT_ADDR, out_l1, cur_fmt, cur_x);
                float *r = (float *)out_l1;
                for (uint32_t l = 0u; l < 16u; ++l) {
                    r[l] = q38_sqrtf(q38_softplus(r[l]));
                }
                FENCE_L1();
            } else {
                const uint32_t s = j - kRtr;
                ds41_mv_one(s & 7u, m.shgu_dram + (s >> 3) * m.shgu_sb, m.shgu_sb, TT_Q38_WFMT_BFP8, TT_DS41_DIM,
                            TT_BM_L1_X_ACT_ADDR, out_l1, cur_fmt, cur_x);
            }
            noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + j * 64u, out_l1, 64u, ID_SYNC);
            ++wr_infl;
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(g_cfg.num_helpers, seq);
        ds41_prof(DS41_PD_M1);
        // M2: the routing (single-pass top-6 on M1's precomputed scores) and the picks' slots
        auto &pk = *(Ds41MoePicks *)(TT_DS41_L1_MOE_PICKS_ADDR + 128u);   // the root's source copy
        ds41_route_from_scores((const float *)TT_BM_L1_SUB_BUF_ADDR, bias, pk.ids, pk.wts);
        noc_read_async(g_cfg.dram_coord[0], m.slot_dram, TT_DS41_L1_ROOT_VEC_ADDR, TT_DS41_EXPERTS * 2u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        const uint16_t *tab = (const uint16_t *)TT_DS41_L1_ROOT_VEC_ADDR;
        pk.n_miss = 0u;
        uint32_t *hz = (uint32_t *)(TT_DS41_L1_MOE_H_AG_ADDR + c * 8192u);
        for (uint32_t j = 0u; j < TT_DS41_TOP_K; ++j) {
            pk.slots[j] = tab[pk.ids[j]];
            pk.n_miss += (pk.slots[j] & TT_DS41_SLOT_MISS) ? 1u : 0u;
            if (pk.slots[j] & TT_DS41_SLOT_MISS) {                        // D5-2: a MISS's h is zeros (M3 writes the others)
                for (uint32_t i = 0u; i < TT_DS41_INTER_CHIP / 2u; ++i) {
                    hz[j * (TT_DS41_INTER_CHIP / 2u) + i] = 0u;
                }
            }
        }
        uint32_t *dst = (uint32_t *)TT_DS41_L1_MOE_PICKS_ADDR;
        const uint32_t *src = (const uint32_t *)&pk;
        for (uint32_t i = 0u; i < 32u; ++i) {
            dst[i] = src[i];
        }
        mcast_all_src_dst(TT_DS41_L1_MOE_PICKS_ADDR, TT_DS41_L1_MOE_PICKS_ADDR, 128u);
        if ((lane_rec != 0u || lane_host != 0ull) && pk.n_miss != 0u && c == 0u) {
            uint32_t *hdr = (uint32_t *)(TT_DS41_L1_ROOT_VEC_ADDR + 1024u);
            hdr[0] = lane_tag;
            hdr[1] = layer;
            hdr[2] = pk.n_miss;
            for (uint32_t j = 0u; j < TT_DS41_TOP_K; ++j) {
                hdr[3u + j] = pk.ids[j];
                hdr[9u + j] = q38_f32_to_u32(pk.wts[j]);
            }
            for (uint32_t j = 15u; j < 16u; ++j) {
                hdr[j] = 0u;
            }
            FENCE_L1();
            if (lane_host != 0ull) {
                // Phase 3: write X_ACT straight into pinned host RAM, 64 B PCIe read-fence (ordering), then 64 B header with tag
                ds41_lane_pcie_write(lane_host + 64ull, TT_BM_L1_X_ACT_ADDR, TT_DS41_DIM * 2u);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                noc_read_pcie_async(lane_host, TT_DS41_L1_ROOT_VEC_ADDR + 1088u, 64u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                ds41_lane_pcie_write(lane_host, TT_DS41_L1_ROOT_VEC_ADDR + 1024u, 64u);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            } else {
                noc_write_async(g_cfg.dram_coord[0], lane_rec + 64u, TT_BM_L1_X_ACT_ADDR, TT_DS41_DIM * 2u, ID_SYNC);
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
    const auto &pk = *(const Ds41MoePicks *)TT_DS41_L1_MOE_PICKS_ADDR;

    const Ds41WarmDesc wd = *(const Ds41WarmDesc *)((const uint32_t *)TT_DS41_L1_ATT_MISC_ADDR + TT_DS41_MOE_MISC_WARM);

    // M3 (D5-2 + Phase S2): task (group p, t < 36) = gate/up strips of Hot BFP4, Warm SFPU-IQ, or Shared expert -> h_ag
    ++g_round;
    seq = g_round;
    if (helper) {
        constexpr uint32_t kHalf = kShGu / 2u;                            // 36
        constexpr uint32_t kBatch = 4u;                                   // tasks a pass (2 staging slots, 8 strip outputs)
        uint32_t tp[kBatch], tt[kBatch], nt = 0u, k = 0u;
        uint32_t cur_fmt = 0xFFFFFFFFu, cur_x = 0xFFFFFFFFu;
        auto flush = [&]() {
            Ds41MvTask st[2u * kBatch];
            uint32_t nr = 0u;
            for (uint32_t i = 0u; i < nt; ++i) {
                if (tp[i] == TT_DS41_TOP_K) {
                    continue;
                }
                const uint32_t sl = pk.slots[tp[i]] & TT_DS41_SLOT_MASK;
                for (uint32_t u = 0u; u < 2u; ++u) {
                    const uint32_t sx = tt[i] + u * kHalf;
                    st[nr] = Ds41MvTask{sx & 7u, m.gu_dram + (sl * 9u + (sx >> 3)) * m.gu_sb, m.gu_sb, TT_Q38_WFMT_BFP4,
                                        TT_BM_L1_X_ACT_ADDR, TT_DS41_L1_GEN_SCRATCH_ADDR + nr * 64u};
                    ++nr;
                }
            }
            ds41_mv_list(st, nr, TT_DS41_DIM, cur_fmt, cur_x);
            uint32_t r = 0u;
            for (uint32_t i = 0u; i < nt; ++i) {
                const uint32_t p = tp[i], t = tt[i];
                const bool shared = p == TT_DS41_TOP_K;
                const float *g, *u;
                if (shared) {                                             // M1's shared w1 / w3 outputs from the root
                    const uint32_t pc = TT_DS41_L1_GEN_SCRATCH_ADDR + 0x1000u + i * 128u;
                    noc_read_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + (kRtr + t) * 64u, pc, 64u, ID_SYNC);
                    noc_read_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + (kRtr + kHalf + t) * 64u, pc + 64u, 64u, ID_SYNC);
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    g = (const float *)pc;
                    u = (const float *)(pc + 64u);
                } else {
                    g = (const float *)(TT_DS41_L1_GEN_SCRATCH_ADDR + r * 64u);
                    u = (const float *)(TT_DS41_L1_GEN_SCRATCH_ADDR + (r + 1u) * 64u);
                    r += 2u;
                }
                uint16_t *hb = (uint16_t *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 0x2000u + i * 64u);
                for (uint32_t l = 0u; l < 16u; ++l) {
                    float v = ds41_swiglu(g[l], u[l], shared ? m.lim_sh : m.lim);
                    if (!shared) {
                        v = v * pk.wts[p];
                    }
                    hb[l] = q38_f32_to_bf16(v);
                }
                FENCE_L1();
                noc_write_async(g_cfg.root_noc0, TT_DS41_L1_MOE_H_AG_ADDR + c * 8192u + (p * TT_DS41_INTER_CHIP + t * 16u) * 2u,
                                TT_DS41_L1_GEN_SCRATCH_ADDR + 0x2000u + i * 64u, 32u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);                              // the h pieces sent before their buffers are reused
            nt = 0u;
        };
        bool has_warm = false;
        for (uint32_t p = 0u; p < TT_DS41_MOE_GROUPS; ++p) {
            if (p != TT_DS41_TOP_K && (pk.slots[p] & TT_DS41_SLOT_MISS)) {
                continue;
            }
            if (p != TT_DS41_TOP_K && (pk.slots[p] & TT_DS41_SLOT_WARM)) {
                has_warm = true;
                continue;
            }
            for (uint32_t t = 0u; t < kHalf; ++t, ++k) {
                if (k % g_cfg.num_helpers != g_cfg.helper_idx) {
                    continue;
                }
                tp[nt] = p;
                tt[nt] = t;
                if (++nt == kBatch) {
                    flush();
                }
            }
        }
        if (nt != 0u) {
            flush();
        }
        if (has_warm) {
            const uint32_t k_tiles = TT_DS41_DIM / 16u;
            const uint32_t in_b = TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE;
            const uint32_t bf16_out = TT_DS41_L1_W_STAGE_ADDR;
            bool prepped = false;
            for (uint32_t p = 0u; p < TT_DS41_TOP_K; ++p) {
                if (!(pk.slots[p] & TT_DS41_SLOT_WARM)) {
                    continue;
                }
                const uint32_t wsl = pk.slots[p] & TT_DS41_SLOT_MASK;
                for (uint32_t t = 0u; t < kHalf; ++t, ++k) {
                    if (k % g_cfg.num_helpers != g_cfg.helper_idx) {
                        continue;
                    }
                    if (!prepped) {
                        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                        ds41_siq_prepare(wd.gu_fmt, false);
                        prepped = true;
                    }
                    const uint32_t sx0 = t, sx1 = t + kHalf;
                    noc_read_async(g_cfg.dram_coord[sx0 & 7u], wd.wgu_dram + (wsl * 9u + (sx0 >> 3)) * wd.wgu_sb, in_b, wd.wgu_sb, 0u);
                    noc_read_async(g_cfg.dram_coord[sx1 & 7u], wd.wgu_dram + (wsl * 9u + (sx1 >> 3)) * wd.wgu_sb, in_b + wd.wgu_sb,
                                   wd.wgu_sb, 0u);
                    noc_wait_id(NOC0_BASE, 0u);
                    sfpu_setup_f32(true);
                    ds41_siq_unpack_strip(wd.gu_fmt, in_b, bf16_out, TT_DS41_DIM);
                    mvmul_setup(TT_Q38_WFMT_BF16, k_tiles, TT_BM_L1_X_ACT_ADDR, true, true);
                    mvmul_strip_hifi2(bf16_out, TT_DS41_L1_GEN_SCRATCH_ADDR, k_tiles, TT_Q38_WFMT_BF16, true);
                    sfpu_setup_f32(true);
                    ds41_siq_unpack_strip(wd.gu_fmt, in_b + wd.wgu_sb, bf16_out, TT_DS41_DIM);
                    mvmul_setup(TT_Q38_WFMT_BF16, k_tiles, TT_BM_L1_X_ACT_ADDR, true, true);
                    mvmul_strip_hifi2(bf16_out, TT_DS41_L1_GEN_SCRATCH_ADDR + 64u, k_tiles, TT_Q38_WFMT_BF16, true);
                    const float *g = (const float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
                    const float *u = (const float *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 64u);
                    uint16_t *hb = (uint16_t *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 128u);
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        hb[l] = q38_f32_to_bf16(ds41_swiglu(g[l], u[l], m.lim) * pk.wts[p]);
                    }
                    FENCE_L1();
                    noc_write_async(g_cfg.root_noc0, TT_DS41_L1_MOE_H_AG_ADDR + c * 8192u + (p * TT_DS41_INTER_CHIP + t * 16u) * 2u,
                                    TT_DS41_L1_GEN_SCRATCH_ADDR + 128u, 32u, ID_SYNC);
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                }
            }
            if (prepped) {
                ds41_siq_finish();
            }
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(g_cfg.num_helpers, seq);
        round_release(seq);
    } else {
        wait_round(seq);
    }
    ds41_prof(DS41_PD_M3);

    // M4: this chip's h rows (written in M3) gathered: BF16 [7][576] (8 KB a chip).
    ++g_round;
    seq = g_round;
    if (root) {
        ds41_prof(DS41_PD_M4_SWIGLU);
        bm_ring_ag_prime(TT_DS41_L1_MOE_H_AG_ADDR, 8192u);
        bm_ag_and_mcast_root(TT_DS41_L1_MOE_H_AG_ADDR, 8192u);
        ds41_prof(DS41_PD_M4_AG);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // M5: helpers lay the 7 inputs out whole ([7][2304] BF16 in X_ACT); helper s < 80: down strip s of each resident pick (ascending
    //     id), then the shared expert's, summed in FP32 in that order -> root SUB_BUF [chip][80][16]; gathered: y.
    ++g_round;
    seq = g_round;
    constexpr uint32_t kDn = TT_DS41_MOE_DN_STRIPS;
    if (helper) {
        const uint32_t s = g_cfg.helper_idx;
        if (s < kDn) {
            // D5-v2: copy only active (non-MISS) groups in 32-bit words (288 words vs 576 halfwords), and only on s < 80
            uint32_t *x = (uint32_t *)TT_BM_L1_X_ACT_ADDR;
            constexpr uint32_t kIcW = TT_DS41_INTER_CHIP / 2u;            // 288
            constexpr uint32_t kInterW = TT_DS41_MOE_INTER / 2u;          // 1,152
            for (uint32_t p = 0u; p < TT_DS41_MOE_GROUPS; ++p) {
                if (p != TT_DS41_TOP_K && (pk.slots[p] & TT_DS41_SLOT_MISS)) {
                    continue;
                }
                uint32_t *xp = x + p * kInterW;
                for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                    const uint32_t *src = (const uint32_t *)(TT_DS41_L1_MOE_H_AG_ADDR + cc * 8192u) + p * kIcW;
                    uint32_t *dst = xp + cc * kIcW;
                    for (uint32_t i = 0u; i < kIcW; ++i) {
                        dst[i] = src[i];
                    }
                }
            }
            FENCE_L1();
            // D5-2 + Phase S2: Hot BFP4 + Shared BFP8 through ds41_mv_list, then Warm SFPU-IQ picks
            uint32_t cur_fmt = 0xFFFFFFFFu, cur_x = 0xFFFFFFFFu;
            Ds41MvTask dt[TT_DS41_MOE_GROUPS];
            uint32_t nd = 0u;
            bool has_warm_dn = false;
            for (uint32_t p = 0u; p < TT_DS41_MOE_GROUPS; ++p) {
                const bool shared = p == TT_DS41_TOP_K;
                if (!shared && (pk.slots[p] & TT_DS41_SLOT_MISS)) {
                    continue;
                }
                if (!shared && (pk.slots[p] & TT_DS41_SLOT_WARM)) {
                    has_warm_dn = true;
                    continue;
                }
                const uint32_t xa = TT_BM_L1_X_ACT_ADDR + p * TT_DS41_MOE_INTER * 2u;
                const uint32_t sl = shared ? 0u : (pk.slots[p] & TT_DS41_SLOT_MASK);
                dt[nd] = shared ? Ds41MvTask{s & 7u, m.shdn_dram + (s >> 3) * m.shdn_sb, m.shdn_sb, TT_Q38_WFMT_BFP8, xa,
                                             TT_DS41_L1_GEN_SCRATCH_ADDR + nd * 64u}
                                : Ds41MvTask{s & 7u, m.dn_dram + (sl * 10u + (s >> 3)) * m.dn_sb, m.dn_sb, TT_Q38_WFMT_BFP4, xa,
                                             TT_DS41_L1_GEN_SCRATCH_ADDR + nd * 64u};
                ++nd;
            }
            ds41_mv_list(dt, nd, TT_DS41_MOE_INTER, cur_fmt, cur_x);
            float acc[16];
            for (uint32_t l = 0u; l < 16u; ++l) {
                acc[l] = 0.0f;
            }
            for (uint32_t i = 0u; i < nd; ++i) {
                const float *o = (const float *)(TT_DS41_L1_GEN_SCRATCH_ADDR + i * 64u);
                for (uint32_t l = 0u; l < 16u; ++l) {
                    acc[l] = acc[l] + o[l];
                }
            }
            if (has_warm_dn) {
                constexpr uint32_t kKT = TT_DS41_MOE_INTER / 16u;
                const uint32_t in_b = TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE;
                const uint32_t bf16_out = TT_DS41_L1_W_STAGE_ADDR;
                wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                ds41_siq_prepare(wd.dn_fmt, false);
                for (uint32_t p = 0u; p < TT_DS41_TOP_K; ++p) {
                    if (!(pk.slots[p] & TT_DS41_SLOT_WARM)) {
                        continue;
                    }
                    const uint32_t wsl = pk.slots[p] & TT_DS41_SLOT_MASK;
                    const uint32_t xa = TT_BM_L1_X_ACT_ADDR + p * TT_DS41_MOE_INTER * 2u;
                    noc_read_async(g_cfg.dram_coord[s & 7u], wd.wdn_dram + (wsl * 10u + (s >> 3)) * wd.wdn_sb, in_b, wd.wdn_sb, 0u);
                    noc_wait_id(NOC0_BASE, 0u);
                    sfpu_setup_f32(true);
                    ds41_siq_unpack_strip(wd.dn_fmt, in_b, bf16_out, TT_DS41_MOE_INTER);
                    mvmul_setup(TT_Q38_WFMT_BF16, kKT, xa, true, true);
                    mvmul_strip_hifi2(bf16_out, TT_DS41_L1_GEN_SCRATCH_ADDR, kKT, TT_Q38_WFMT_BF16, true);
                    const float *o = (const float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        acc[l] = acc[l] + o[l];
                    }
                }
                ds41_siq_finish();
            }
            float *out = (float *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 0x3000u);
            for (uint32_t l = 0u; l < 16u; ++l) {
                out[l] = acc[l];
            }
            FENCE_L1();
            noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + c * kDn * 64u + s * 64u, TT_DS41_L1_GEN_SCRATCH_ADDR + 0x3000u, 64u,
                            ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        bm_ring_ag_prime(TT_BM_L1_SUB_BUF_ADDR, kDn * 64u);
        round_collect(g_cfg.num_helpers, seq);
        ds41_prof(DS41_PD_M5);
        if ((lane_rec != 0u || lane_host != 0ull) && pk.n_miss != 0u) {
            while (*(volatile uint32_t *)TT_DS41_L1_LANE_SEQ_ADDR != lane_tag) {
                FENCE();
            }
            FENCE();
            ds41_prof(DS41_PD_M5_LANE);
            float *y = (float *)(TT_BM_L1_SUB_BUF_ADDR + c * kDn * 64u);
            const float *p3 = (const float *)TT_DS41_L1_LANE_P3_ADDR;
            for (uint32_t i = 0u; i < TT_DS41_DIM_CHIP; ++i) {
                y[i] = y[i] + p3[i];
            }
        }
        bm_ag_and_mcast_root(TT_BM_L1_SUB_BUF_ADDR, kDn * 64u);
        ds41_prof(DS41_PD_M5_AG);
        round_release(seq);
    } else {
        wait_round(seq);
    }
}
