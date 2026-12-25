// tt-strata Q-D Wave 2-2: DeepSeek-V4.1 DSpark speculative drafter firmware ops (OP_DSPARK_SEED, OP_DSPARK_DRAFT).
// 3 blocks, block_size <= 5, sliding_window = 128 (bidirectional across block + ring), 128 routed experts top-3 (scale 1.5,
// BFP4 strips pulled from pinned host RAM over PCIe Gen5 x16), shared trunk LM head + 4-chip sharded Markov head + confidence head.
// Included by brisc_ds41_bm.cpp inside namespace ds41bm after ds41_verify.h.
#pragma once

#include "ds41_desc.h"

static inline const Ds41DsparkDesc &ds41_ddesc() {
    return *(const Ds41DsparkDesc *)TT_DS41_L1_DSPARK_DESC_ADDR;
}

static inline const float *ds41_dspark_rope(uint32_t t) {
    return (const float *)(TT_DS41_L1_DSPARK_ROPE_ADDR + t * 256u);
}

// DSpark routing: 128 experts, top-3, exact (score + bias descending, id ascending) selection, ascending id output, scale 1.5.
static inline void ds41_dspark_route(const float *s, const float *bias, uint32_t *ids, float *wts) {
    uint32_t pick[TT_DS41_DSPARK_TOPK];
    float pv[TT_DS41_DSPARK_TOPK];
    for (uint32_t j = 0u; j < TT_DS41_DSPARK_TOPK; ++j) {
        pick[j] = 0xFFFFFFFFu;
        pv[j] = 0.0f;
    }
    for (uint32_t e = 0u; e < TT_DS41_DSPARK_EXPERTS; ++e) {
        const float v = s[e] + bias[e];
        if (pick[TT_DS41_DSPARK_TOPK - 1u] != 0xFFFFFFFFu && !(v > pv[TT_DS41_DSPARK_TOPK - 1u])) {
            continue;
        }
        uint32_t pos = TT_DS41_DSPARK_TOPK - 1u;
        while (pos > 0u && (pick[pos - 1u] == 0xFFFFFFFFu || v > pv[pos - 1u])) {
            pick[pos] = pick[pos - 1u];
            pv[pos] = pv[pos - 1u];
            --pos;
        }
        pick[pos] = e;
        pv[pos] = v;
    }
    float sum = 0.0f;
    for (uint32_t j = 0u; j < TT_DS41_DSPARK_TOPK; ++j) {
        sum = sum + s[pick[j]];
    }
    const float r = q38_recipf(sum + 1e-20f);
    for (uint32_t j = 0u; j < TT_DS41_DSPARK_TOPK; ++j) {
        uint32_t m = j;
        for (uint32_t i = j + 1u; i < TT_DS41_DSPARK_TOPK; ++i) {
            m = pick[i] < pick[m] ? i : m;
        }
        const uint32_t t = pick[j];
        pick[j] = pick[m];
        pick[m] = t;
        ids[j] = pick[j];
        wts[j] = s[pick[j]] * r * TT_DS41_ROUTE_SCALE;
    }
}

// TT_DS41_OP_DSPARK_SEED: seed DSpark's 3 sliding-window rings from trunk taps [n][3][5120] F32 in DRAM ch 0.
// arg0 = gdesc, arg1 = dspark_desc, arg2 = n (1..128), layer_start = p0, layer_end = tap_dram.
[[gnu::noinline, gnu::optimize("Os")]] static void ds41_dspark_seed(const BmCmd &cmd, volatile BmStatus &st) {
    const bool helper = !g_cfg.is_lead;
    const bool root = g_cfg.core_idx == 0u;
    const uint32_t c = g_cfg.chip_idx, h = g_cfg.helper_idx;
    ++g_round;
    if (root) {
        noc_read_async(g_cfg.dram_coord[0], cmd.arg0, TT_BM_L1_LAYERS_ADDR, TT_DS41_FWD_DESC_BYTES, ID_SYNC);
        noc_read_async(g_cfg.dram_coord[0], cmd.arg1, TT_DS41_L1_DSPARK_DESC_ADDR, sizeof(Ds41DsparkDesc), ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        mcast_all_src_dst(TT_BM_L1_LAYERS_ADDR, TT_BM_L1_LAYERS_ADDR, TT_DS41_FWD_DESC_BYTES);
        mcast_all_src_dst(TT_DS41_L1_DSPARK_DESC_ADDR, TT_DS41_L1_DSPARK_DESC_ADDR, sizeof(Ds41DsparkDesc));
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    const Ds41DsparkDesc &d = ds41_ddesc();
    const uint32_t n = cmd.arg2, p0 = cmd.layer_start, tap_dram = cmd.layer_end;
    const uint32_t t0 = wall_clock_lo();

    for (uint32_t a = 0u; a < n; a += TT_DS41_MAX_VER) {
        const uint32_t na = (n - a < TT_DS41_MAX_VER) ? (n - a) : TT_DS41_MAX_VER;
        ds41_root_load_mcast(d.rope_dram + a * 256u, TT_DS41_L1_DSPARK_ROPE_ADDR, na * 256u);

        // 1: main_proj = sum_{j=0..2} fc_j @ tap[j] -> [4 chips][na][1280] F32 in SUB_BUF
        float acc[TT_DS41_MAX_VER][16];
        if (helper && h < 80u) {
            for (uint32_t t = 0u; t < na; ++t) {
                for (uint32_t l = 0u; l < 16u; ++l) {
                    acc[t][l] = 0.0f;
                }
            }
        }
        constexpr uint32_t kKT = TT_DS41_DIM / 16u;                       // 320
        for (uint32_t j = 0u; j < 3u; ++j) {
            ++g_round;
            uint32_t seq = g_round;
            if (helper && h < TT_DS41_MHC_OWNERS) {
                uint16_t *xn = (uint16_t *)TT_DS41_L1_VER_XN_ADDR;        // [4 kt][8][16] BF16 = 1,024 B
                for (uint32_t i = 0u; i < 256u; ++i) {
                    ((uint32_t *)xn)[i] = 0u;
                }
                for (uint32_t t = 0u; t < na; ++t) {
                    noc_read_async(g_cfg.dram_coord[0],
                                   tap_dram + (((a + t) * 3u + j) * TT_DS41_DIM + h * TT_DS41_MHC_DIMS) * 4u,
                                   TT_DS41_L1_GEN_SCRATCH_ADDR, 256u, ID_SYNC);
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    const float *sr = (const float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
                    for (uint32_t k4 = 0u; k4 < 4u; ++k4) {
                        uint16_t *dst = xn + (k4 * 8u + t) * 16u;
                        for (uint32_t e = 0u; e < 16u; ++e) {
                            dst[e] = q38_f32_to_bf16(sr[k4 * 16u + e]);
                        }
                    }
                }
                FENCE_L1();
                round_contribute(TT_DS41_L1_VER_XN_ADDR, TT_BM_L1_X_ACT_ADDR + h * 1024u, 1024u, h, seq);
                wait_round(seq);
            } else if (root) {
                round_collect(TT_DS41_MHC_OWNERS, seq);
                mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, kKT * 256u);
                round_release(seq);
            } else {
                wait_round(seq);
            }
            if (helper && h < 80u) {
                noc_read_async(g_cfg.dram_coord[h & 7u], d.fc_dram[j] + (h >> 3) * d.fc_sb, TT_DS41_L1_W_STAGE_ADDR, d.fc_sb, 0u);
                wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                mvmul_setup(TT_Q38_WFMT_BFP8, kKT, TT_BM_L1_X_ACT_ADDR, true, false);
                noc_wait_id(NOC0_BASE, 0u);
                mvmul_strip_groups<true>(TT_DS41_L1_W_STAGE_ADDR, TT_BM_L1_X_ACT_ADDR, kKT * 256u, TT_DS41_L1_GEN_SCRATCH_ADDR,
                                         512u, kKT, TT_Q38_WFMT_BFP8, na);
                const float *ov = (const float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
                for (uint32_t t = 0u; t < na; ++t) {
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        acc[t][l] = acc[t][l] + ov[t * 16u + l];
                    }
                }
            }
        }
        const uint32_t kYStride = na * TT_DS41_DIM_CHIP * 4u;
        ++g_round;
        uint32_t seq = g_round;
        if (helper && h < 80u) {
            float *out_s = (float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
            for (uint32_t t = 0u; t < na; ++t) {
                for (uint32_t l = 0u; l < 16u; ++l) {
                    out_s[t * 16u + l] = acc[t][l];
                }
            }
            FENCE_L1();
            for (uint32_t t = 0u; t < na; ++t) {
                noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + (c * na + t) * (TT_DS41_DIM_CHIP * 4u) + h * 64u,
                                TT_DS41_L1_GEN_SCRATCH_ADDR + t * 64u, 64u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            round_contribute(0u, 0u, 0u, h, seq);
            wait_round(seq);
        } else if (root) {
            round_collect(80u, seq);
            bm_ring_ag_prime(TT_BM_L1_SUB_BUF_ADDR, kYStride);
            bm_ag_and_mcast_root(TT_BM_L1_SUB_BUF_ADDR, kYStride);
            round_release(seq);
        } else {
            wait_round(seq);
        }

        // 2: enc.output_norm -> X_ACT [320 kt][8][16] BF16 (80 KB) across na parallel helpers
        ++g_round;
        seq = g_round;
        if (helper && h < na) {
            const uint32_t t = h;
            float *mx = (float *)TT_DS41_L1_W_STAGE_ADDR;                 // 20 KB
            float *nw = (float *)(TT_DS41_L1_W_STAGE_ADDR + 0x6000u);     // 20 KB
            noc_read_async(g_cfg.dram_coord[0], d.enc_norm_dram, TT_DS41_L1_W_STAGE_ADDR + 0x6000u, TT_DS41_DIM * 4u, ID_SYNC);
            for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                const float *sr = (const float *)(TT_BM_L1_SUB_BUF_ADDR + (cc * na + t) * (TT_DS41_DIM_CHIP * 4u));
                for (uint32_t i = 0u; i < TT_DS41_DIM_CHIP; ++i) {
                    mx[cc * TT_DS41_DIM_CHIP + i] = sr[i];
                }
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            const float r = ds41_rms_scale(mx, TT_DS41_DIM, 1.0f / float(TT_DS41_DIM), d.eps);
            uint16_t *xb = (uint16_t *)(TT_DS41_L1_W_STAGE_ADDR + 0xC000u);
            for (uint32_t i = 0u; i < TT_DS41_DIM; ++i) {
                xb[i] = q38_f32_to_bf16(mx[i] * r * nw[i]);
            }
            FENCE_L1();
            round_contribute(TT_DS41_L1_W_STAGE_ADDR + 0xC000u, TT_DS41_L1_ATT_PVPART_ADDR + t * (TT_DS41_DIM * 2u),
                             TT_DS41_DIM * 2u, t, seq);
            wait_round(seq);
        } else if (root) {
            round_collect(na, seq);
            uint32_t *xz = (uint32_t *)TT_BM_L1_X_ACT_ADDR;
            for (uint32_t i = 0u; i < kKT * 64u; ++i) {
                xz[i] = 0u;
            }
            for (uint32_t t = 0u; t < na; ++t) {
                const uint32_t *sr = (const uint32_t *)(TT_DS41_L1_ATT_PVPART_ADDR + t * (TT_DS41_DIM * 2u));
                for (uint32_t kt = 0u; kt < kKT; ++kt) {
                    uint32_t *dr = (uint32_t *)((uint16_t *)TT_BM_L1_X_ACT_ADDR + (kt * 8u + t) * 16u);
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        dr[w] = sr[kt * 8u + w];
                    }
                }
            }
            FENCE_L1();
            mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, kKT * 256u);
            round_release(seq);
        } else {
            wait_round(seq);
        }

        // 3: Per DSpark block: wkv (wa strips 20..27) -> kv_norm -> plain RoPE -> ring[(p0 + a + t) % 128]
        constexpr uint32_t kKvStrips = TT_DS41_KV_CHIP / 16u;             // 8
        const uint32_t kKvStride = kKvStrips * na * 64u;
        for (uint32_t b = 0u; b < TT_DS41_DSPARK_BLOCKS; ++b) {
            ds41_root_load_mcast(d.blk[b].attn_misc_dram, TT_DS41_L1_ATT_MISC_ADDR, 16384u);
            Ds41AttnDesc ad = *(const Ds41AttnDesc *)TT_DS41_L1_ATT_MISC_ADDR;
            ad.ring_dram += ((cmd.flags >> TT_DS41_CMD_SLOT_SHIFT) & TT_DS41_CMD_SLOT_MASK) * ds41_gdesc().slot_ring_stride;
            ++g_round;
            seq = g_round;
            if (helper && h < kKvStrips) {
                const uint32_t s = 20u + h;
                noc_read_async(g_cfg.dram_coord[s & 7u], ad.wa_dram + (s >> 3) * ad.wa_sb, TT_DS41_L1_W_STAGE_ADDR, ad.wa_sb, 0u);
                wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                mvmul_setup(TT_Q38_WFMT_BFP8, kKT, TT_BM_L1_X_ACT_ADDR, true, false);
                noc_wait_id(NOC0_BASE, 0u);
                mvmul_strip_groups<true>(TT_DS41_L1_W_STAGE_ADDR, TT_BM_L1_X_ACT_ADDR, kKT * 256u, TT_DS41_L1_GEN_SCRATCH_ADDR,
                                         512u, kKT, TT_Q38_WFMT_BFP8, na);
                round_contribute(TT_DS41_L1_GEN_SCRATCH_ADDR, TT_BM_L1_SUB_BUF_ADDR + c * kKvStride + h * (na * 64u), na * 64u, h,
                                 seq);
                wait_round(seq);
            } else if (root) {
                round_collect(kKvStrips, seq);
                bm_ring_ag_prime(TT_BM_L1_SUB_BUF_ADDR, kKvStride);
                bm_ag_and_mcast_root(TT_BM_L1_SUB_BUF_ADDR, kKvStride);
                round_release(seq);
            } else {
                wait_round(seq);
            }
            ++g_round;
            seq = g_round;
            if (helper && h < na) {
                const uint32_t t = h;
                const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR;
                float *kv = (float *)TT_DS41_L1_W_STAGE_ADDR;
                for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                    const float *g = ag + cc * kKvStrips * na * 16u;
                    for (uint32_t s = 0u; s < kKvStrips; ++s) {
                        const float *sr = g + (s * na + t) * 16u;
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            kv[cc * TT_DS41_KV_CHIP + s * 16u + l] = sr[l];
                        }
                    }
                }
                const float *misc = ds41_att_misc();
                const float rk = ds41_rms_scale(kv, TT_DS41_HEAD_DIM, 1.0f / float(TT_DS41_HEAD_DIM), d.eps);
                const float *wkn = misc + TT_DS41_ATT_MISC_KVN;
                for (uint32_t i = 0u; i < TT_DS41_HEAD_DIM; ++i) {
                    kv[i] = kv[i] * rk * wkn[i];
                }
                ds41_rope_tail(kv, ds41_dspark_rope(t), false);
                uint16_t *kvb = (uint16_t *)(TT_DS41_L1_W_STAGE_ADDR + 0x1000u);
                for (uint32_t i = 0u; i < TT_DS41_HEAD_DIM; ++i) {
                    kvb[i] = q38_f32_to_bf16(kv[i]);
                }
                FENCE_L1();
                const uint32_t slot = (p0 + a + t) % TT_DS41_WINDOW;
                noc_write_async(g_cfg.dram_coord[slot & 7u], ad.ring_dram + (slot >> 3) * 1024u, TT_DS41_L1_W_STAGE_ADDR + 0x1000u,
                                1024u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                round_contribute(0u, 0u, 0u, t, seq);
                wait_round(seq);
            } else if (root) {
                round_collect(na, seq);
                round_release(seq);
            } else {
                wait_round(seq);
            }
        }
    }
    if (root) {
        st.total_cycles = wall_clock_lo() - t0;
    }
}

// DSpark bidirectional window attention: ring[max(0, p0 - 128) .. p0 - 1] + current block KV[0 .. T - 1], no causal mask,
// never mutates ring_dram.
[[gnu::noinline, gnu::optimize("Os")]] static void ds41_dspark_attn(const Ds41AttnDesc &a, const Ds41DsparkDesc &d, uint32_t p0, uint32_t T) {
    const bool helper = !g_cfg.is_lead;
    const bool root = g_cfg.core_idx == 0u;
    const uint32_t c = g_cfg.chip_idx, h = g_cfg.helper_idx;
    const float *misc = ds41_att_misc();
    const float eps = d.eps;
    constexpr uint32_t kWaQ = TT_DS41_Q_LORA_CHIP / 16u;                  // 20
    constexpr uint32_t kWa = (TT_DS41_Q_LORA_CHIP + TT_DS41_KV_CHIP) / 16u; // 28
    const uint32_t kStep1Stride = kWa * T * 64u;

    // 1: batched wq_a (20) + wkv (8) -> [4 chips][28][T][16] F32 in SUB_BUF
    ++g_round;
    uint32_t seq = g_round;
    if (helper) {
        const Ds41MvSeg sg = {a.wa_dram, a.wa_sb, TT_Q38_WFMT_BFP8, TT_DS41_DIM, TT_BM_L1_X_ACT_ADDR, kWa, 0u};
        ds41_ver_mv_segs(&sg, 1u, TT_BM_L1_SUB_BUF_ADDR + c * kStep1Stride, T);
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (root) {
        round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, kStep1Stride, seq);
    } else {
        wait_round(seq);
    }

    // 2: T helpers compute cur_kv[0..T-1] (kv_norm + plain RoPE -> BF16) in parallel with T helpers computing q_norm[0..T-1]
    ++g_round;
    seq = g_round;
    if (helper && h < 2u * T) {
        const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR;
        if (h < T) {
            const uint32_t t = h;
            float *kv = (float *)TT_DS41_L1_W_STAGE_ADDR;
            for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                const float *g = ag + cc * kWa * T * 16u;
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
            ds41_rope_tail(kv, ds41_dspark_rope(t), false);
            uint16_t *kvb = (uint16_t *)(TT_DS41_L1_W_STAGE_ADDR + 0x1000u);
            for (uint32_t i = 0u; i < TT_DS41_HEAD_DIM; ++i) {
                kvb[i] = q38_f32_to_bf16(kv[i]);
            }
            FENCE_L1();
            round_contribute(TT_DS41_L1_W_STAGE_ADDR + 0x1000u, TT_DS41_L1_DSPARK_CURKV_ADDR + t * 1024u, 1024u, h, seq);
        } else {
            const uint32_t t = h - T;
            float *qa = (float *)TT_DS41_L1_W_STAGE_ADDR;
            for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                const float *g = ag + cc * kWa * T * 16u;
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
                             TT_DS41_Q_LORA * 2u, h, seq);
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
        FENCE_L1();
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, (TT_DS41_Q_LORA / 16u) * 256u);
        mcast_all_src_dst(TT_DS41_L1_DSPARK_CURKV_ADDR, TT_DS41_L1_DSPARK_CURKV_ADDR, T * 1024u);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 3: batched wq_b (512 strips, K = 1280, rows = T) + fused plain RoPE + BF16 -> helpers 0..31 VER_Q_BUF (ZERO DRAM!)
    ++g_round;
    seq = g_round;
    if (helper) {
        ds41_ver_wqb_to_qbuf(a.wqb_dram, a.wqb_sb, T, TT_DS41_L1_DSPARK_ROPE_ADDR, 256u);
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(g_cfg.num_helpers, seq);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 4+5+6-repack (PHASE S1-4: 5-round KV-shared Zero-DRAM L1-to-L1 bidirectional attention across all T <= 5 tokens!)
    constexpr float kScale = 0.044194173824159216f;
    const uint32_t nw_ring = (p0 < TT_DS41_WINDOW) ? p0 : TT_DS41_WINDOW;
    const uint32_t w_start = (p0 > TT_DS41_WINDOW) ? (p0 - TT_DS41_WINDOW) : 0u;
    const uint32_t n_tot = nw_ring + T;
    const uint32_t n_kc = (n_tot + 7u) / 8u;                              // <= 17
    const uint32_t n_pv_blk = (n_tot + 127u) / 128u;                      // <= 2
    const uint32_t q_bytes = T * 16384u;                                  // <= 80 KB
    const uint32_t p_row_bytes = n_pv_blk * 256u + 64u;                   // <= 576 B
    const uint32_t p_bytes = T * TT_DS41_HEADS_CHIP * p_row_bytes;        // <= 46 KB
    const uint32_t sc_base = (q_bytes > p_bytes) ? q_bytes : p_bytes;
    const uint32_t sc_stride = n_kc * 512u;                               // <= 8.7 KB
    if (root) {
        uint32_t *xz = (uint32_t *)TT_BM_L1_X_ACT_ADDR;
        for (uint32_t i = 0u; i < 32768u; ++i) {
            xz[i] = 0u;
        }
    }

    // 4p: 32 helpers transpose local VER_Q_BUF -> Q_strip[0..T-1] -> SUB_BUF
    ++g_round;
    seq = g_round;
    if (helper && h < 32u) {
        for (uint32_t lt = 0u; lt < T; ++lt) {
            const uint16_t *qb_t = (const uint16_t *)(TT_DS41_L1_VER_Q_BUF_ADDR + lt * 512u);
            uint16_t *tile = (uint16_t *)(TT_DS41_L1_GEN_SCRATCH_ADDR + lt * 512u);
            for (uint32_t row = 0u; row < TT_DS41_HEADS_CHIP; ++row) {
                const uint16_t *src = qb_t + row * 16u;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    tile[(i >> 1) * 32u + (i & 1u) * 16u + row] = src[i];
                }
            }
            FENCE_L1();
            noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + lt * 16384u + h * 512u,
                            TT_DS41_L1_GEN_SCRATCH_ADDR + lt * 512u, 512u, ID_SYNC);
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(32u, seq);
        mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_SUB_BUF_ADDR, q_bytes);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 4a: n_kc (<= 17) helpers read 8 KV rows ONCE -> VER_V_CACHE -> FPU QK for all T queries
    ++g_round;
    seq = g_round;
    if (helper && h < n_kc) {
        const uint32_t r0 = h * 8u, cn = (n_tot - r0 < 8u) ? (n_tot - r0) : 8u;
        for (uint32_t j = 0u; j < cn; ++j) {
            const uint32_t idx = r0 + j;
            if (idx < nw_ring) {
                const uint32_t slot = (w_start + idx) % TT_DS41_WINDOW;
                noc_read_async(g_cfg.dram_coord[slot & 7u], a.ring_dram + (slot >> 3) * 1024u,
                               TT_DS41_L1_W_STAGE_ADDR + j * 1024u, 1024u, ID_SYNC);
            } else {
                const uint32_t *sr = (const uint32_t *)(TT_DS41_L1_DSPARK_CURKV_ADDR + (idx - nw_ring) * 1024u);
                uint32_t *dr = (uint32_t *)(TT_DS41_L1_W_STAGE_ADDR + j * 1024u);
                for (uint32_t w = 0u; w < 256u; ++w) {
                    dr[w] = sr[w];
                }
            }
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        constexpr uint32_t kKx = TT_DS41_L1_VER_V_CACHE_ADDR;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t *src = (const uint32_t *)(TT_DS41_L1_W_STAGE_ADDR + j * 1024u);
            uint32_t *dst = (uint32_t *)(kKx + j * 32u);
            if (j < cn) {
                for (uint32_t kt = 0u; kt < 32u; ++kt) {
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        dst[w] = src[w];
                    }
                    src += 8;
                    dst += 64;
                }
            } else {
                for (uint32_t kt = 0u; kt < 32u; ++kt) {
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        dst[w] = 0u;
                    }
                    dst += 64;
                }
            }
        }
        FENCE_L1();
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
        mvmul_setup(TT_Q38_WFMT_BF16, 32u, kKx, true, false);
        for (uint32_t lt = 0u; lt < T; ++lt) {
            const uint32_t out_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + lt * 512u;
            mvmul_strip_groups<true>(TT_BM_L1_SUB_BUF_ADDR + lt * 16384u, kKx, 32u * 256u, out_l1, 512u, 32u,
                                     TT_Q38_WFMT_BF16, cn);
            noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + sc_base + lt * sc_stride + h * 512u, out_l1, 512u, ID_SYNC);
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(n_kc, seq);
        mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR + sc_base, TT_BM_L1_SUB_BUF_ADDR + sc_base, T * sc_stride);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 4b: 16 * T helpers compute exact bidirectional softmax + sink -> P[0..T-1] at SUB_BUF + 0
    ++g_round;
    seq = g_round;
    if (helper && h < TT_DS41_HEADS_CHIP * T) {
        const uint32_t lt = h >> 4, hh = h & 15u;
        const float *sc_all = (const float *)(TT_BM_L1_SUB_BUF_ADDR + sc_base + lt * sc_stride) + hh;
        const float sink = misc[TT_DS41_ATT_MISC_SINK + c * TT_DS41_HEADS_CHIP + hh];
        float *sv = (float *)TT_DS41_L1_W_STAGE_ADDR;
        float m = sink;
        for (uint32_t r = 0u; r < n_tot; ++r) {
            const float vv = sc_all[r * 16u] * kScale;
            sv[r] = vv;
            m = vv > m ? vv : m;
        }
        float den = q38_expf(sink - m);
        constexpr uint32_t kPout = TT_DS41_L1_W_STAGE_ADDR + 0x2000u;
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
        *(float *)(kPout + n_pv_blk * 256u) = q38_recipf(den);
        FENCE_L1();
        round_contribute(kPout, TT_BM_L1_SUB_BUF_ADDR + (lt * TT_DS41_HEADS_CHIP + hh) * p_row_bytes, p_row_bytes, h, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(TT_DS41_HEADS_CHIP * T, seq);
        mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_SUB_BUF_ADDR, p_bytes);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 4c: 16 * n_pv_blk (<= 32) helpers read kVt from 4a helpers' VER_V_CACHE over L1 NoC -> FPU PV -> own VER_PV_OUT
    ++g_round;
    seq = g_round;
    if (helper && h < 16u * n_pv_blk) {
        const uint32_t sl16 = h / n_pv_blk, blk = h % n_pv_blk, r0 = blk * 128u;
        constexpr uint32_t kVt = TT_DS41_L1_W_STAGE_ADDR + 0x4000u;
        constexpr uint32_t kPx = TT_DS41_L1_W_STAGE_ADDR + 0x8000u;
        const uint32_t v_off0 = (sl16 * 2u) * 256u, v_off1 = (sl16 * 2u + 1u) * 256u;
        for (uint32_t g = 0u; g < 16u; ++g) {
            const uint32_t src_h = blk * 16u + g;
            if (src_h < n_kc) {
                if (src_h == h) {
                    const uint32_t *s0 = (const uint32_t *)(TT_DS41_L1_VER_V_CACHE_ADDR + v_off0);
                    const uint32_t *s1 = (const uint32_t *)(TT_DS41_L1_VER_V_CACHE_ADDR + v_off1);
                    uint32_t *d0 = (uint32_t *)(kVt + g * 256u);
                    uint32_t *d1 = (uint32_t *)(kVt + 4096u + g * 256u);
                    for (uint32_t w = 0u; w < 64u; ++w) {
                        d0[w] = s0[w];
                        d1[w] = s1[w];
                    }
                } else {
                    const uint32_t sc = g_cfg.helper_coords[src_h];
                    noc_read_async(sc, TT_DS41_L1_VER_V_CACHE_ADDR + v_off0, kVt + g * 256u, 256u, ID_SYNC);
                    noc_read_async(sc, TT_DS41_L1_VER_V_CACHE_ADDR + v_off1, kVt + 4096u + g * 256u, 256u, ID_SYNC);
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
        for (uint32_t lt = 0u; lt < T; ++lt) {
            for (uint32_t hd = 0u; hd < TT_DS41_HEADS_CHIP; ++hd) {
                const uint32_t *pr =
                    (const uint32_t *)((const uint16_t *)(TT_BM_L1_SUB_BUF_ADDR + (lt * TT_DS41_HEADS_CHIP + hd) * p_row_bytes) + r0);
                uint32_t *dp = (uint32_t *)(px + (((hd >> 3) * 8u) * 8u + (hd & 7u)) * 16u);
                for (uint32_t kt = 0u; kt < 8u; ++kt) {
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        dp[w] = pr[w];
                    }
                    pr += 8;
                    dp += 64;
                }
            }
            FENCE_L1();
            const uint32_t out_l1 = TT_DS41_L1_VER_PV_OUT_ADDR + lt * 2048u;
            for (uint32_t di = 0u; di < 2u; ++di) {
                mvmul_strip_groups<true>(kVt + di * 4096u, kPx, 8u * 256u, out_l1 + di * 1024u, 512u, 8u, TT_Q38_WFMT_BF16,
                                         TT_DS41_HEADS_CHIP);
            }
        }
        FENCE_L1();
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(16u * n_pv_blk, seq);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 4d: 64 helpers reduce PV partials from VER_PV_OUT -> scale + inv-RoPE -> directly into Root's wo_a X_ACT!
    ++g_round;
    seq = g_round;
    if (helper && h < 64u) {
        const uint32_t d32 = h >> 1, grp = h & 1u, sl16 = d32 >> 1, di = d32 & 1u;
        for (uint32_t lt = 0u; lt < T; ++lt) {
            for (uint32_t blk = 0u; blk < n_pv_blk; ++blk) {
                const uint32_t src_h = sl16 * n_pv_blk + blk;
                const uint32_t src_addr = TT_DS41_L1_VER_PV_OUT_ADDR + lt * 2048u + di * 1024u + grp * 512u;
                const uint32_t dst_addr = TT_DS41_L1_W_STAGE_ADDR + (lt * n_pv_blk + blk) * 512u;
                if (src_h == h) {
                    const uint32_t *sp = (const uint32_t *)src_addr;
                    uint32_t *dp = (uint32_t *)dst_addr;
                    for (uint32_t w = 0u; w < 128u; ++w) {
                        dp[w] = sp[w];
                    }
                } else {
                    noc_read_async(g_cfg.helper_coords[src_h], src_addr, dst_addr, 512u, ID_SYNC);
                }
            }
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        const float *pv_all = (const float *)TT_DS41_L1_W_STAGE_ADDR;
        uint16_t *ob_buf = (uint16_t *)(TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE);
        for (uint32_t lhd = 0u; lhd < 8u; ++lhd) {
            const uint32_t hd = grp * 8u + lhd;
            for (uint32_t lt = 0u; lt < T; ++lt) {
                const float rden = *(const float *)(TT_BM_L1_SUB_BUF_ADDR + (lt * TT_DS41_HEADS_CHIP + hd) * p_row_bytes +
                                                    n_pv_blk * 256u);
                const float *pv = pv_all + lt * n_pv_blk * 128u + lhd * 16u;
                float ov[16];
                for (uint32_t e = 0u; e < 16u; ++e) {
                    float acc = pv[e];
                    for (uint32_t blk = 1u; blk < n_pv_blk; ++blk) {
                        acc = acc + pv[blk * 128u + e];
                    }
                    ov[e] = acc * rden;
                }
                if (d32 >= 28u) {
                    const float *cst = ds41_dspark_rope(lt) + (d32 - 28u) * 16u;
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        const float a0 = ov[2u * i], b0 = ov[2u * i + 1u];
                        const float cc = cst[2u * i], ss = -cst[2u * i + 1u];
                        ov[2u * i] = a0 * cc - b0 * ss;
                        ov[2u * i + 1u] = a0 * ss + b0 * cc;
                    }
                }
                uint16_t *ob = ob_buf + (lhd * T + lt) * 16u;
                for (uint32_t e = 0u; e < 16u; ++e) {
                    ob[e] = q38_f32_to_bf16(ov[e]);
                }
            }
        }
        FENCE_L1();
        for (uint32_t lhd = 0u; lhd < 8u; ++lhd) {
            const uint32_t kt = lhd * 32u + d32;
            noc_write_async(g_cfg.root_noc0, TT_BM_L1_X_ACT_ADDR + grp * 65536u + kt * 256u,
                            TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE + lhd * T * 32u, T * 32u, ID_SYNC);
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(64u, seq);
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, 131072u);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    constexpr uint32_t kOa = TT_DS41_O_GROUPS_CHIP * TT_DS41_O_LORA / 16u;  // 128
    const uint32_t kOaStride = kOa * T * 64u;
    ++g_round;
    seq = g_round;
    if (helper) {
        ds41_ver_mv_helpers(a.woa_dram, 4096u, kOa, TT_Q38_WFMT_BFP8, a.woa_sb, TT_BM_L1_X_ACT_ADDR,
                            TT_BM_L1_X_ACT_ADDR + 65536u, kOa / 2u, TT_BM_L1_SUB_BUF_ADDR + c * kOaStride, T, false, false);
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (root) {
        round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, kOaStride, seq);
    } else {
        wait_round(seq);
    }

    // 7: 64 helpers repack SUB_BUF -> X_ACT (128 KB)
    ++g_round;
    seq = g_round;
    if (helper && h < 64u) {
        const uint32_t cc = h >> 4, s0 = (h & 15u) * 8u;
        const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR + cc * kOa * T * 16u;
        uint16_t *dst = (uint16_t *)TT_DS41_L1_GEN_SCRATCH_ADDR;
        for (uint32_t i = 0u; i < 8u * 8u * 8u; ++i) {
            ((uint32_t *)dst)[i] = 0u;
        }
        for (uint32_t ls = 0u; ls < 8u; ++ls) {
            for (uint32_t t = 0u; t < T; ++t) {
                const float *sr = ag + ((s0 + ls) * T + t) * 16u;
                uint16_t *dr = dst + (ls * 8u + t) * 16u;
                for (uint32_t e = 0u; e < 16u; ++e) {
                    dr[e] = q38_f32_to_bf16(sr[e]);
                }
            }
        }
        FENCE_L1();
        round_contribute(TT_DS41_L1_GEN_SCRATCH_ADDR, TT_BM_L1_X_ACT_ADDR + h * 2048u, 2048u, h, seq);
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
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (root) {
        round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, kObStride, seq);
    } else {
        wait_round(seq);
    }
}

// DSpark MoE sub-block: 128 routed experts (top-3, BFP4 pulled over PCIe from pinned host RAM) + 1 shared expert (BFP8 GDDR6).
[[gnu::noinline, gnu::optimize("Os")]] static void ds41_dspark_moe(const Ds41DsparkBlockDesc &blk, uint32_t T) {
    const bool helper = !g_cfg.is_lead;
    const bool root = g_cfg.core_idx == 0u;
    const uint32_t c = g_cfg.chip_idx, h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    constexpr uint32_t kRtr = TT_DS41_DSPARK_EXPERTS / 16u;               // 8
    constexpr uint32_t kShGu = TT_DS41_MOE_GU_STRIPS;                     // 72
    constexpr uint32_t kHalf = kShGu / 2u;                                // 36
    constexpr uint32_t kTokHBytes = 4u * TT_DS41_INTER_CHIP * 2u;         // 4,608 B (3 routed + 1 shared, 64-B aligned)
    constexpr uint32_t kHAgBase = TT_BM_L1_SUB_BUF_ADDR + 0x20000u;       // [4 chips][T][4608 B] <= 92 KB
    static_assert((kTokHBytes & 63u) == 0u);
    static_assert(0x20000u + TT_DS41_CHIPS * TT_DS41_DSPARK_MAX_T * kTokHBytes <= 0x63000u);
    const uint64_t exp_host = (uint64_t(blk.exp_host_hi) << 32) | blk.exp_host_lo;
    const uint64_t exp_stride = 72ull * uint64_t(blk.gu_sb) + 80ull * uint64_t(blk.dn_sb);

    // M1: 80 helpers (8 router BF16 + 72 shgu BFP8, rows = T) -> SUB_BUF [80][T][16] F32
    ++g_round;
    uint32_t seq = g_round;
    if (helper && h < kRtr + kShGu) {
        const uint32_t k_tiles = TT_DS41_DIM / 16u, x_gstride = k_tiles * 256u;
        const bool is_rtr = h < kRtr;
        const uint32_t wfmt = is_rtr ? TT_Q38_WFMT_BF16 : TT_Q38_WFMT_BFP8;
        const uint32_t s = is_rtr ? h : (h - kRtr);
        const uint32_t dram = is_rtr ? blk.rtr_dram : blk.shgu_dram;
        const uint32_t sb = is_rtr ? blk.rtr_sb : blk.shgu_sb;
        noc_read_async(g_cfg.dram_coord[s & 7u], dram + (s >> 3) * sb, TT_DS41_L1_W_STAGE_ADDR, sb, 0u);
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
        mvmul_setup(wfmt, k_tiles, TT_BM_L1_X_ACT_ADDR, true, false);
        noc_wait_id(NOC0_BASE, 0u);
        mvmul_strip_groups<true>(TT_DS41_L1_W_STAGE_ADDR, TT_BM_L1_X_ACT_ADDR, x_gstride, TT_DS41_L1_GEN_SCRATCH_ADDR, 512u,
                                 k_tiles, wfmt, T);
        if (is_rtr) {
            float *r = (float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t l = 0u; l < 16u; ++l) {
                    r[t * 16u + l] = q38_sqrtf(q38_softplus(r[t * 16u + l]));
                }
            }
            FENCE_L1();
        }
        round_contribute(TT_DS41_L1_GEN_SCRATCH_ADDR, TT_BM_L1_SUB_BUF_ADDR + h * (T * 64u), T * 64u, h, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(kRtr + kShGu, seq);
        // M2: route T tokens (128 experts, top-3), build ascending unique list (<= 15 experts)
        noc_read_async(g_cfg.dram_coord[0], blk.rtr_bias_dram, TT_DS41_L1_ROOT_VEC_ADDR, TT_DS41_DSPARK_EXPERTS * 4u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        const float *bias = (const float *)TT_DS41_L1_ROOT_VEC_ADDR;
        const float *m1 = (const float *)TT_BM_L1_SUB_BUF_ADDR;
        auto *pks = (Ds41MoePicks *)TT_DS41_L1_VER_PICKS_SRC_ADDR;
        float sc_t[TT_DS41_DSPARK_EXPERTS];
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t j = 0u; j < kRtr; ++j) {
                const float *sr = m1 + (j * T + t) * 16u;
                for (uint32_t l = 0u; l < 16u; ++l) {
                    sc_t[j * 16u + l] = sr[l];
                }
            }
            ds41_dspark_route(sc_t, bias, pks[t].ids, pks[t].wts);
            pks[t].n_miss = 0u;
        }
        uint32_t *ucnt_p = (uint32_t *)TT_DS41_L1_VER_UNIQ_ADDR;
        auto *uarr = (Ds41VerUniqRes *)(TT_DS41_L1_VER_UNIQ_ADDR + 16u);
        uint32_t nu = 0u;
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t q = 0u; q < TT_DS41_DSPARK_TOPK; ++q) {
                const uint16_t id = uint16_t(pks[t].ids[q]);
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
                    uarr[pos].slot = id;
                    uarr[pos].cnt = 1u;
                    uarr[pos].tok[0] = uint8_t(t);
                    uarr[pos].pick[0] = uint8_t(q);
                    ++nu;
                }
            }
        }
        ucnt_p[0] = nu;
        ucnt_p[1] = 0u;
        mcast_all_src_dst(TT_DS41_L1_VER_PICKS_SRC_ADDR, TT_DS41_L1_VER_PICKS_ADDR, T * 128u);
        mcast_all_src_dst(TT_DS41_L1_VER_UNIQ_ADDR, TT_DS41_L1_VER_UNIQ_ADDR, 16u + nu * sizeof(Ds41VerUniqRes));
        round_release(seq);
    } else {
        wait_round(seq);
    }

    const auto *pks = (const Ds41MoePicks *)TT_DS41_L1_VER_PICKS_ADDR;
    const uint32_t nu = ((const uint32_t *)TT_DS41_L1_VER_UNIQ_ADDR)[0];
    const auto *uarr = (const Ds41VerUniqRes *)(TT_DS41_L1_VER_UNIQ_ADDR + 16u);

    // M3: Double-buffered 2-slot routed experts (GDDR6 or PCIe) + shared expert across 112 helpers -> h_ag
    ++g_round;
    seq = g_round;
    if (helper) {
        const uint32_t k_tiles = TT_DS41_DIM / 16u, x_gstride = k_tiles * 256u;
        const uint32_t res_tasks = nu * kHalf;
        const uint32_t res_cnt = (res_tasks > h) ? ((res_tasks - 1u - h) / nh + 1u) : 0u;
        auto issue_gu = [&](uint32_t task, uint32_t slot) {
            const uint32_t u = task / kHalf, st = task % kHalf;
            const uint32_t id = uint32_t(uarr[u].id);
            const uint32_t base = TT_DS41_L1_W_STAGE_ADDR + slot * TT_DS41_W_SLOT_STRIDE;
            if (id < blk.n_dram_exp) {
                const uint32_t sx0 = st, sx1 = st + kHalf;
                noc_read_async(g_cfg.dram_coord[sx0 & 7u], blk.exp_dram_gu + (id * 9u + (sx0 >> 3)) * blk.gu_sb, base, blk.gu_sb,
                               slot);
                noc_read_async(g_cfg.dram_coord[sx1 & 7u], blk.exp_dram_gu + (id * 9u + (sx1 >> 3)) * blk.gu_sb, base + blk.gu_sb,
                               blk.gu_sb, slot);
            } else {
                const uint64_t eb = exp_host + uint64_t(id - blk.n_dram_exp) * exp_stride;
                noc_read_pcie_async(eb + uint64_t(st) * blk.gu_sb, base, blk.gu_sb, slot);
                noc_read_pcie_async(eb + uint64_t(st + kHalf) * blk.gu_sb, base + blk.gu_sb, blk.gu_sb, slot);
            }
        };
        if (res_cnt > 0u) {
            for (uint32_t i = 0u; i < 2u && i < res_cnt; ++i) {
                issue_gu(h + i * nh, i & 1u);
            }
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(TT_Q38_WFMT_BFP4, k_tiles, TT_BM_L1_X_ACT_ADDR, true, false);
            for (uint32_t i = 0u; i < res_cnt; ++i) {
                const uint32_t task = h + i * nh, slot = i & 1u;
                const uint32_t u = task / kHalf, st = task % kHalf;
                const Ds41VerUniqRes &ur = uarr[u];
                const uint32_t base = TT_DS41_L1_W_STAGE_ADDR + slot * TT_DS41_W_SLOT_STRIDE;
                noc_wait_id(NOC0_BASE, slot);
                mvmul_strip_groups<false>(base, TT_BM_L1_X_ACT_ADDR, x_gstride, TT_DS41_L1_GEN_SCRATCH_ADDR, 512u, k_tiles,
                                          TT_Q38_WFMT_BFP4, T);
                mvmul_strip_groups<false>(base + blk.gu_sb, TT_BM_L1_X_ACT_ADDR, x_gstride, TT_DS41_L1_GEN_SCRATCH_ADDR + 512u,
                                          512u, k_tiles, TT_Q38_WFMT_BFP4, T);
                if (i + 2u < res_cnt) {
                    issue_gu(h + (i + 2u) * nh, slot);
                }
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
                        dst[l] = q38_f32_to_bf16(ds41_swiglu(gg[tok * 16u + l], uu[tok * 16u + l], blk.lim) * wt);
                    }
                }
                FENCE_L1();
                for (uint32_t k = 0u; k < ur.cnt; ++k) {
                    const uint32_t tok = ur.tok[k], pk_i = ur.pick[k];
                    noc_write_async(g_cfg.root_noc0,
                                    kHAgBase + (c * T + tok) * kTokHBytes + (pk_i * TT_DS41_INTER_CHIP + st * 16u) * 2u,
                                    hb_l1 + k * 32u, 32u, ID_SYNC);
                }
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        const uint32_t tot_tasks = res_tasks + kHalf;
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
                    hb[t * 16u + l] = q38_f32_to_bf16(ds41_swiglu(gg[t * 16u + l], uu[t * 16u + l], blk.lim_sh));
                }
            }
            FENCE_L1();
            for (uint32_t t = 0u; t < T; ++t) {
                noc_write_async(g_cfg.root_noc0,
                                kHAgBase + (c * T + t) * kTokHBytes + (TT_DS41_DSPARK_TOPK * TT_DS41_INTER_CHIP + st * 16u) * 2u,
                                TT_DS41_L1_GEN_SCRATCH_ADDR + 1024u + t * 32u, 32u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(nh, seq);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // M4: all-gather h_ag ([4 chips][T][4,608 B])
    ++g_round;
    seq = g_round;
    if (root) {
        bm_ring_ag_prime(kHAgBase, T * kTokHBytes);
        bm_ag_and_mcast_root(kHAgBase, T * kTokHBytes);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // M5: 80 helpers with 2-slot W_STAGE + 2-slot VER_XH double-buffering (GDDR6/PCIe routed + GDDR6 shared) -> SUB_BUF
    const uint32_t kYStride = T * TT_DS41_DIM_CHIP * 4u;
    ++g_round;
    seq = g_round;
    if (helper && h < 80u) {
        const uint32_t s = h, dcoord = g_cfg.dram_coord[s & 7u], s_ch = s >> 3;
        constexpr uint32_t kKT = TT_DS41_MOE_INTER / 16u;                 // 144
        const uint32_t st_addr[2] = {TT_DS41_L1_W_STAGE_ADDR, TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE};
        const uint32_t xh_addr[2] = {TT_DS41_L1_VER_XH_ADDR, TT_DS41_L1_VER_XH1_ADDR};
        const uint32_t out_addr[2] = {TT_DS41_L1_GEN_SCRATCH_ADDR, TT_DS41_L1_GEN_SCRATCH_ADDR + 512u};
        float acc[TT_DS41_DSPARK_MAX_T][16];
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t l = 0u; l < 16u; ++l) {
                acc[t][l] = 0.0f;
            }
        }
        auto issue_dn = [&](uint32_t idx_u, uint32_t slot) {
            if (idx_u < nu) {
                const uint32_t id = uint32_t(uarr[idx_u].id);
                if (id < blk.n_dram_exp) {
                    noc_read_async(dcoord, blk.exp_dram_dn + (id * 10u + s_ch) * blk.dn_sb, st_addr[slot], blk.dn_sb, slot);
                } else {
                    const uint64_t eb = exp_host + uint64_t(id - blk.n_dram_exp) * exp_stride;
                    noc_read_pcie_async(eb + 72ull * uint64_t(blk.gu_sb) + uint64_t(s) * blk.dn_sb, st_addr[slot], blk.dn_sb,
                                        slot);
                }
            } else if (idx_u == nu) {
                noc_read_async(dcoord, blk.shdn_dram + s_ch * blk.shdn_sb, st_addr[slot], blk.shdn_sb, slot);
            }
        };
        auto pack_xh_res = [&](uint32_t xh_base, const Ds41VerUniqRes &ur) {
            for (uint32_t k = 0u; k < ur.cnt; ++k) {
                const uint32_t tok = ur.tok[k], pk_i = ur.pick[k];
                for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                    const uint32_t *src =
                        (const uint32_t *)(kHAgBase + (cc * T + tok) * kTokHBytes + pk_i * TT_DS41_INTER_CHIP * 2u);
                    uint32_t *dst = (uint32_t *)(xh_base + (cc * 36u * 8u + k) * 32u);
                    for (uint32_t kt = 0u; kt < 36u; ++kt) {
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            dst[w] = src[w];
                        }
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
                        (const uint32_t *)(kHAgBase + (cc * T + t) * kTokHBytes + TT_DS41_DSPARK_TOPK * TT_DS41_INTER_CHIP * 2u);
                    uint32_t *dst = (uint32_t *)(xh_base + (cc * 36u * 8u + t) * 32u);
                    for (uint32_t kt = 0u; kt < 36u; ++kt) {
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            dst[w] = src[w];
                        }
                        src += 8;
                        dst += 64;
                    }
                }
            }
            FENCE_L1();
        };
        if (nu > 0u) {
            issue_dn(0u, 0u);
            issue_dn(1u, 1u);
            pack_xh_res(xh_addr[0], uarr[0]);
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(TT_Q38_WFMT_BFP4, kKT, xh_addr[0], true, false);
            for (uint32_t u = 0u; u < nu; ++u) {
                const uint32_t slot = u & 1u, nslot = slot ^ 1u;
                const Ds41VerUniqRes &ur = uarr[u];
                noc_wait_id(NOC0_BASE, slot);
                if (g_mvmul_cfg.x_addr != xh_addr[slot]) {
                    set_base_pipelined(L1Base::Unpack1, xh_addr[slot]);
                    g_mvmul_cfg.x_addr = xh_addr[slot];
                }
                mvmul_strip_lofi<false>(st_addr[slot], out_addr[slot], kKT, TT_Q38_WFMT_BFP4, 0u, 0u, 0u, 0u, 0u, false);
                if (u + 2u <= nu) {
                    wait_tensix(WAIT_UNPACK0);
                    issue_dn(u + 2u, slot);
                }
                if (u + 1u < nu) {
                    pack_xh_res(xh_addr[nslot], uarr[u + 1u]);
                } else {
                    pack_xh_sh(xh_addr[nslot]);
                }
                wait_tensix(WAIT_PACK);
                const float *ov = (const float *)out_addr[slot];
                for (uint32_t k = 0u; k < ur.cnt; ++k) {
                    const uint32_t tok = ur.tok[k];
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        acc[tok][l] = acc[tok][l] + ov[k * 16u + l];
                    }
                }
            }
        } else {
            issue_dn(0u, 0u);
            pack_xh_sh(xh_addr[0]);
        }
        const uint32_t sh_slot = nu & 1u;
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
        mvmul_setup(TT_Q38_WFMT_BFP8, kKT, xh_addr[sh_slot], true, false);
        noc_wait_id(NOC0_BASE, sh_slot);
        mvmul_strip_hifi2(st_addr[sh_slot], out_addr[0], kKT, TT_Q38_WFMT_BFP8, false);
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
        bm_ring_ag_prime(TT_BM_L1_SUB_BUF_ADDR, kYStride);
        bm_ag_and_mcast_root(TT_BM_L1_SUB_BUF_ADDR, kYStride);
        round_release(seq);
    } else {
        wait_round(seq);
    }
}

// DSpark final collapse (saving pre-norm xh to d.x_scr_dram) + output_norm + shared trunk LM head (1 pass) +
// T sequential 4-chip sharded Markov bias steps + confidence head -> st.top1_tok[0..T-1], st.top1_logit[0..T-1].
[[gnu::noinline, gnu::optimize("Os")]] static void ds41_dspark_head(const Ds41TailDesc &td, const Ds41DsparkDesc &d, uint32_t T, uint32_t y_tok,
                                               volatile BmStatus &st) {
    const bool helper = !g_cfg.is_lead;
    const bool owner = ds41_mhc_is_owner();
    const bool root = g_cfg.core_idx == 0u;
    const uint32_t o = g_cfg.helper_idx, c = g_cfg.chip_idx, nh = g_cfg.num_helpers;
    constexpr uint32_t kStripsPerCh = (TT_DS41_HEAD_STRIPS + 7u) / 8u;    // 253

    // H1: collapse + save pre-norm xh -> d.x_scr_dram + norm with d.out_norm_dram -> X_ACT
    if (owner) {
        noc_read_async(g_cfg.dram_coord[0], d.out_norm_dram + o * (TT_DS41_MHC_DIMS * 4u), TT_DS41_L1_MHC_W_ADDR,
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
            noc_write_async(g_cfg.dram_coord[0], d.x_scr_dram + (t * TT_DS41_DIM + o * TT_DS41_MHC_DIMS) * 4u,
                            TT_DS41_L1_VER_X_ADDR + t * 256u, 256u, ID_SYNC);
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
                                            TT_DS41_MHC_OWNERS, d.eps);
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
                for (uint32_t e = 0u; e < 16u; ++e) {
                    dst[e] = row64[k4 * 16u + e];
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

    // H2: 1-pass shared trunk LM head -> 8-channel striped d.logits_dram
    ++g_round;
    seq = g_round;
    if (helper) {
        const uint32_t count = (TT_DS41_HEAD_STRIPS > o) ? ((TT_DS41_HEAD_STRIPS - 1u - o) / nh + 1u) : 0u;
        if (count > 0u) {
            constexpr uint32_t kKT = TT_DS41_DIM / 16u, kXStride = kKT * 256u;
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(TT_Q38_WFMT_BFP8, kKT, TT_BM_L1_X_ACT_ADDR, true, false);
            for (uint32_t i = 0u; i < 2u && i < count; ++i) {
                const uint32_t s = o + i * nh;
                noc_read_async(g_cfg.dram_coord[s & 7u], td.head_dram + (s >> 3) * td.head_sb,
                               TT_DS41_L1_W_STAGE_ADDR + (i & 1u) * TT_DS41_W_SLOT_STRIDE, td.head_sb, i & 1u);
            }
            uint32_t wr_infl = 0u;
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t s = o + i * nh, slot = i & 1u;
                noc_wait_id(NOC0_BASE, slot);
                const uint32_t stage = TT_DS41_L1_W_STAGE_ADDR + slot * TT_DS41_W_SLOT_STRIDE;
                const uint32_t out_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + (i & 7u) * 512u;
                if (wr_infl == 8u) {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    wr_infl = 0u;
                }
                uint32_t nc = 0u, na = 0u, nb = 0u;
                if (i + 2u < count) {
                    const uint32_t ns = o + (i + 2u) * nh;
                    nc = g_cfg.dram_coord[ns & 7u];
                    na = td.head_dram + (ns >> 3) * td.head_sb;
                    nb = td.head_sb;
                }
                mvmul_strip_groups<true>(stage, TT_BM_L1_X_ACT_ADDR, kXStride, out_l1, 512u, kKT, TT_Q38_WFMT_BFP8, T, nc, na, nb,
                                         slot);
                for (uint32_t t = 0u; t < T; ++t) {
                    noc_write_async(g_cfg.dram_coord[s & 7u], d.logits_dram + (t * kStripsPerCh + (s >> 3)) * 64u,
                                    out_l1 + t * 64u, 64u, ID_SYNC);
                }
                ++wr_infl;
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        round_contribute(0u, 0u, 0u, o, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(nh, seq);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // H3: T sequential 4-chip sharded Markov bias steps (markov_w1 from pinned host RAM, markov_w2 in GDDR6 BFP8 LoFi K=256)
    const uint64_t mk_w1_host = (uint64_t(d.mk_w1_host_hi) << 32) | d.mk_w1_host_lo;
    uint32_t prev_tok = y_tok;
    for (uint32_t step_i = 0u; step_i < T; ++step_i) {
        const uint32_t e_l1 = TT_DS41_L1_DSPARK_MK_E_ADDR + step_i * 512u;
        ++g_round;
        seq = g_round;
        if (root) {
            noc_read_pcie_async(mk_w1_host + uint64_t(prev_tok) * 512ull, e_l1, 512u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            mcast_all_src_dst(e_l1, e_l1, 512u);
            round_release(seq);
        } else {
            wait_round(seq);
        }
        ++g_round;
        seq = g_round;
        if (helper) {
            const uint32_t count = (TT_DS41_HEAD_STRIPS > o) ? ((TT_DS41_HEAD_STRIPS - 1u - o) / nh + 1u) : 0u;
            float bv = -1e30f;
            uint32_t bi = 0xFFFFFFFFu;
            if (count > 0u) {
                constexpr uint32_t kMkKT = TT_DS41_DSPARK_RANK / 16u;     // 16
                for (uint32_t i = 0u; i < 2u && i < count; ++i) {
                    const uint32_t s = o + i * nh;
                    noc_read_async(g_cfg.dram_coord[s & 7u], d.mk_w2_dram + (s >> 3) * d.mk_w2_sb,
                                   TT_DS41_L1_W_STAGE_ADDR + (i & 1u) * TT_DS41_W_SLOT_STRIDE, d.mk_w2_sb, i & 1u);
                }
                wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                mvmul_setup(TT_Q38_WFMT_BFP8, kMkKT, e_l1, true, true);
                for (uint32_t i = 0u; i < count; ++i) {
                    const uint32_t s = o + i * nh, slot = i & 1u;
                    noc_read_async(g_cfg.dram_coord[s & 7u], d.logits_dram + (step_i * kStripsPerCh + (s >> 3)) * 64u,
                                   TT_DS41_L1_GEN_SCRATCH_ADDR + 256u, 64u, ID_SYNC);
                    noc_wait_id(NOC0_BASE, slot);
                    const uint32_t stage = TT_DS41_L1_W_STAGE_ADDR + slot * TT_DS41_W_SLOT_STRIDE;
                    const uint32_t out_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR;
                    uint32_t nc = 0u, na = 0u, nb = 0u;
                    if (i + 2u < count) {
                        const uint32_t ns = o + (i + 2u) * nh;
                        nc = g_cfg.dram_coord[ns & 7u];
                        na = d.mk_w2_dram + (ns >> 3) * d.mk_w2_sb;
                        nb = d.mk_w2_sb;
                    }
                    mvmul_strip_groups<false>(stage, e_l1, 512u, out_l1, 64u, kMkKT, TT_Q38_WFMT_BFP8, 1u, nc, na, nb, slot);
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    const float *bias = (const float *)out_l1;
                    const float *lg = (const float *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 256u);
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        const uint32_t idx = s * 16u + l;
                        const float val = lg[l] + bias[l];
                        if (val > bv || (val == bv && idx < bi)) {
                            bv = val;
                            bi = idx;
                        }
                    }
                }
            }
            uint32_t *res = (uint32_t *)TT_DS41_L1_GEN_SCRATCH_ADDR;
            res[0] = q38_f32_to_u32(bv);
            res[1] = c * TT_DS41_VOCAB_CHIP + bi;
            FENCE_L1();
            round_contribute(TT_DS41_L1_GEN_SCRATCH_ADDR, TT_BM_L1_SUB_BUF_ADDR + o * 64u, 64u, o, seq);
            wait_round(seq);
        } else if (root) {
            round_collect(nh, seq);
            float bv = -1e30f;
            uint32_t bi = 0xFFFFFFFFu;
            for (uint32_t hh = 0u; hh < nh; ++hh) {
                const uint32_t *r = (const uint32_t *)(TT_BM_L1_SUB_BUF_ADDR + hh * 64u);
                const float val = q38_u32_to_f32(r[0]);
                const uint32_t idx = r[1];
                if (val > bv || (val == bv && idx < bi)) {
                    bv = val;
                    bi = idx;
                }
            }
            uint32_t *mine = (uint32_t *)(TT_DS41_L1_HEAD_AG_ADDR + c * 64u);
            mine[0] = q38_f32_to_u32(bv);
            mine[1] = bi;
            bm_ring_ag_prime(TT_DS41_L1_HEAD_AG_ADDR, 64u);
            bm_ag_and_mcast_root(TT_DS41_L1_HEAD_AG_ADDR, 64u);
            float best = -1e30f;
            uint32_t tok = 0u;
            for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                const uint32_t *pr = (const uint32_t *)(TT_DS41_L1_HEAD_AG_ADDR + cc * 64u);
                const float pv = q38_u32_to_f32(pr[0]);
                const uint32_t pi = pr[1];
                if (cc == 0u || pv > best || (pv == best && pi < tok)) {
                    best = pv;
                    tok = pi;
                }
            }
            st.top1_tok[step_i] = int32_t(tok);
            prev_tok = tok;
            round_release(seq);
        } else {
            wait_round(seq);
        }
    }

    // H4: Confidence head: sigmoid([xh[t], markov_w1[prev[t]]] @ conf_proj) in parallel across T helpers
    ++g_round;
    seq = g_round;
    if (helper && o < T) {
        const uint32_t t = o;
        constexpr uint32_t kCpBytes = (TT_DS41_DIM + TT_DS41_DSPARK_RANK) * 4u;
        noc_read_async(g_cfg.dram_coord[0], d.x_scr_dram + t * (TT_DS41_DIM * 4u), TT_DS41_L1_W_STAGE_ADDR, TT_DS41_DIM * 4u,
                       ID_SYNC);
        noc_read_async(g_cfg.dram_coord[0], d.conf_proj_dram, TT_DS41_L1_W_STAGE_ADDR + 0x6000u, kCpBytes, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        const float *xh = (const float *)TT_DS41_L1_W_STAGE_ADDR;
        const float *cp = (const float *)(TT_DS41_L1_W_STAGE_ADDR + 0x6000u);
        const uint16_t *er = (const uint16_t *)(TT_DS41_L1_DSPARK_MK_E_ADDR + t * 512u);
        float dot = 0.0f;
        for (uint32_t j = 0u; j < TT_DS41_DIM; ++j) {
            dot = dot + xh[j] * cp[j];
        }
        for (uint32_t j = 0u; j < TT_DS41_DSPARK_RANK; ++j) {
            dot = dot + q38_bf16_to_f32(er[j]) * cp[TT_DS41_DIM + j];
        }
        float *out_cf = (float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
        out_cf[0] = q38_sigmoid(dot);
        FENCE_L1();
        round_contribute(TT_DS41_L1_GEN_SCRATCH_ADDR, TT_BM_L1_SUB_BUF_ADDR + t * 64u, 64u, t, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(T, seq);
        for (uint32_t t = 0u; t < T; ++t) {
            st.top1_logit[t] = *(const float *)(TT_BM_L1_SUB_BUF_ADDR + t * 64u);
        }
        round_release(seq);
    } else {
        wait_round(seq);
    }
}

// TT_DS41_OP_DSPARK_DRAFT: run 3 DSpark blocks + shared trunk LM head + Markov head + confidence head.
// arg0 = gdesc, arg1 = dspark_desc, arg2 = y_tok, rows = T (1..5), layer_start = p0, layer_end = flags.
[[gnu::noinline, gnu::optimize("Os")]] static void ds41_dspark_draft(const BmCmd &cmd, volatile BmStatus &st) {
    const bool root = g_cfg.core_idx == 0u;
    const bool owner = ds41_mhc_is_owner();
    const uint32_t o = g_cfg.helper_idx;
    const uint32_t T = cmd.rows, p0 = cmd.layer_start, y_tok = cmd.arg2;
    ++g_round;
    if (root) {
        noc_read_async(g_cfg.dram_coord[0], cmd.arg0, TT_BM_L1_LAYERS_ADDR, TT_DS41_FWD_DESC_BYTES, ID_SYNC);
        noc_read_async(g_cfg.dram_coord[0], cmd.arg1, TT_DS41_L1_DSPARK_DESC_ADDR, sizeof(Ds41DsparkDesc), ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        const Ds41DsparkDesc &d0 = ds41_ddesc();
        noc_read_async(g_cfg.dram_coord[0], d0.rope_dram, TT_DS41_L1_DSPARK_ROPE_ADDR, T * 256u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        mcast_all_src_dst(TT_BM_L1_LAYERS_ADDR, TT_BM_L1_LAYERS_ADDR, TT_DS41_FWD_DESC_BYTES);
        mcast_all_src_dst(TT_DS41_L1_DSPARK_DESC_ADDR, TT_DS41_L1_DSPARK_DESC_ADDR, sizeof(Ds41DsparkDesc));
        mcast_all_src_dst(TT_DS41_L1_DSPARK_ROPE_ADDR, TT_DS41_L1_DSPARK_ROPE_ADDR, T * 256u);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    const Ds41GlobalDesc &g = ds41_gdesc();
    const Ds41DsparkDesc &d = ds41_ddesc();
    const uint32_t t0 = wall_clock_lo();

    // Load [y, noise x (T - 1)] embeddings into owner VER_H_ADDR and init pre = [1, 0, 0, 0]
    if (owner) {
        float *h_all = (float *)TT_DS41_L1_VER_H_ADDR;
        float *pre_all = (float *)TT_DS41_L1_VER_PRE_ADDR;
        for (uint32_t t = 0u; t < T; ++t) {
            float *ht = h_all + t * (TT_DS41_HC * TT_DS41_MHC_DIMS);
            noc_read_async(g_cfg.dram_coord[0], d.embed_dram + (t * TT_DS41_DIM + o * TT_DS41_MHC_DIMS) * 4u,
                           uint32_t(uintptr_t(ht)), 256u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t j = 1u; j < TT_DS41_HC; ++j) {
                for (uint32_t e = 0u; e < TT_DS41_MHC_DIMS; ++e) {
                    ht[j * TT_DS41_MHC_DIMS + e] = ht[e];
                }
            }
            pre_all[t * TT_DS41_HC + 0u] = 1.0f;
            pre_all[t * TT_DS41_HC + 1u] = pre_all[t * TT_DS41_HC + 2u] = pre_all[t * TT_DS41_HC + 3u] = 0.0f;
        }
    }

    for (uint32_t b = 0u; b < TT_DS41_DSPARK_BLOCKS; ++b) {
        const Ds41DsparkBlockDesc &blk = d.blk[b];
        if (owner && b == 0u) {
            ds41_mhc_owner_load(blk.fn_attn_dram, blk.attn_norm_dram);
        }
        ds41_ver_mhc_pre(T, d.hc_iters, blk.mhc_attn_dram, d.eps, d.hc_eps);
        ds41_root_load_mcast(blk.attn_misc_dram, TT_DS41_L1_ATT_MISC_ADDR, 16384u);
        {
            Ds41AttnDesc ad = *(const Ds41AttnDesc *)TT_DS41_L1_ATT_MISC_ADDR;
            ad.ring_dram += ((cmd.flags >> TT_DS41_CMD_SLOT_SHIFT) & TT_DS41_CMD_SLOT_MASK) * g.slot_ring_stride;
            ds41_dspark_attn(ad, d, p0, T);
        }
        if (owner) {
            ds41_mhc_owner_load(blk.fn_ffn_dram, blk.ffn_norm_dram);
            ds41_ver_mhc_post_owner(T, TT_BM_L1_SUB_BUF_ADDR);
        }
        ds41_ver_mhc_pre(T, d.hc_iters, blk.mhc_ffn_dram, d.eps, d.hc_eps);
        ds41_dspark_moe(blk, T);
        if (owner) {
            if (b + 1u < TT_DS41_DSPARK_BLOCKS) {
                const Ds41DsparkBlockDesc &nblk = d.blk[b + 1u];
                ds41_mhc_owner_load(nblk.fn_attn_dram, nblk.attn_norm_dram);
            }
            ds41_ver_mhc_post_owner(T, TT_BM_L1_SUB_BUF_ADDR);
        }
    }

    ds41_root_load_mcast(g.tail_misc_dram, TT_DS41_L1_ATT_MISC_ADDR, 64u);
    const Ds41TailDesc td = *(const Ds41TailDesc *)TT_DS41_L1_ATT_MISC_ADDR;
    ds41_dspark_head(td, d, T, y_tok, st);
    if (root) {
        st.total_cycles = wall_clock_lo() - t0;
    }
}
