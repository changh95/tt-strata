// tt-strata Q-D D3-3c: DeepSeek's attention on the device, the window part (docs/tt/deepseek-lab.md "D3-0"): TP4 matvecs on the
// Tensix FPU (wq_a + wkv fused and gathered, wq_b local, wo_a local, wo_b gathered) and the scalar steps of ds41_attn_math.h
// (q / kv norms and RoPE on the root, 7 helpers a head computing flash partials over the window's latent rows, one merger a head
// with the sink and the inverse RoPE). Included by brisc_ds41_bm.cpp inside namespace ds41bm.
#pragma once

#include "ds41_attn_math.h"

// R = 1 matvec of this chip's strips on the helpers: strip s (K = k, format wfmt, sb bytes in DRAM) on channel s & 7 at
// dram + (s >> 3) * sb; its input is x0 for s < n0, else x1 (BF16 in L1); its 16 FP32 outputs go to the root at out + s * 64.
// Helper h takes s = h, h + nh, ...; returns once its writes landed (no round).
static void ds41_mv_helpers(uint32_t dram, uint32_t k, uint32_t n_strips, uint32_t wfmt, uint32_t sb, uint32_t x0, uint32_t x1,
                            uint32_t n0, uint32_t out, bool hifi2) {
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
        if (hifi2) {
            mvmul_strip_groups<true>(stage, x_cur, k * 2u, out_l1, 64u, k_tiles, wfmt, 1u, nc, na, nb, slot);
        } else {
            mvmul_strip_groups<false>(stage, x_cur, k * 2u, out_l1, 64u, k_tiles, wfmt, 1u, nc, na, nb, slot);
        }
        noc_write_async(g_cfg.root_noc0, out + s * 64u, out_l1, 64u, ID_SYNC);
        ++wr_infl;
    }
    noc_wait_id(NOC0_BASE, ID_SYNC);
}

// Inputs of one window-attention sub-block (all DRAM addresses; strips on all 8 channels, the rest on channel 0).
struct Ds41AttnDesc {
    uint32_t wa_dram, wa_sb;            // wq_a (20 strips) + wkv (8 strips) of this chip, K 5120, BFP8
    uint32_t wqb_dram, wqb_sb;          // wq_b: this chip's 16 heads, 512 strips, K 1280, BFP8
    uint32_t woa_dram, woa_sb;          // wo_a: this chip's 2 groups, 128 strips, K 4096, BFP8
    uint32_t wob_dram, wob_sb;          // wo_b: this chip's 1,280 rows, 80 strips, K 8192, BFP8
    uint32_t ring_dram;                 // the layer's window ring: slot s on channel s & 7 at ring + (s >> 3) * 1024, BF16 [512]
    uint32_t pos;                       // this token's position
    uint32_t pad[6];
};
static_assert(sizeof(Ds41AttnDesc) == 64u);

static inline const float *ds41_att_misc() {
    return (const float *)TT_DS41_L1_ATT_MISC_ADDR;
}

// The window-attention sub-block, all cores, with X_ACT = the normed input (BF16 [5120]) and the misc block on every core.
// On return y (FP32 [5120], [chip][80 strips][16] = global order) is in SUB_BUF on every core. Root writes this token's latent
// into the ring and keeps the 16 heads' outputs (BF16) at TT_DS41_L1_ATT_HEADS_DBG_ADDR.
static void ds41_attn_window(const Ds41AttnDesc &a) {
    const bool helper = !g_cfg.is_lead;
    const bool root = g_cfg.core_idx == 0u;
    const uint32_t c = g_cfg.chip_idx;
    const float *misc = ds41_att_misc();
    const float eps = misc[TT_DS41_ATT_MISC_EPS];
    const float *cs = misc + TT_DS41_ATT_MISC_CS;
    constexpr uint32_t kWa = 28u, kWaQ = TT_DS41_Q_LORA_CHIP / 16u;          // 28 strips: 20 of wq_a, 8 of wkv
    constexpr uint32_t kWaStride = kWa * 64u;

    // 1: wq_a + wkv, gathered across chips -> [chip][28][16] FP32 in SUB_BUF everywhere.
    ++g_round;
    uint32_t seq = g_round;
    if (helper) {
        ds41_mv_helpers(a.wa_dram, TT_DS41_DIM, kWa, TT_Q38_WFMT_BFP8, a.wa_sb, TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, kWa,
                        TT_BM_L1_SUB_BUF_ADDR + c * kWaStride, true);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, kWaStride, seq);
    } else {
        wait_round(seq);
    }

    // 2: root: q_norm -> BF16 X_ACT [1280] (wq_b's input); kv_norm + RoPE -> the latent, BF16, into the ring.
    ++g_round;
    seq = g_round;
    if (root) {
        const float *ag = (const float *)TT_BM_L1_SUB_BUF_ADDR;
        float *qa = (float *)TT_DS41_L1_ATT_PARTS_ADDR;                       // root scratch (lead L1 at the same offset is free)
        float *kv = qa + TT_DS41_Q_LORA;
        for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
            for (uint32_t s = 0u; s < kWa; ++s) {
                for (uint32_t l = 0u; l < 16u; ++l) {
                    const float v = ag[(cc * kWa + s) * 16u + l];
                    if (s < kWaQ) {
                        qa[cc * TT_DS41_Q_LORA_CHIP + s * 16u + l] = v;
                    } else {
                        kv[cc * TT_DS41_KV_CHIP + (s - kWaQ) * 16u + l] = v;
                    }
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
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, TT_DS41_Q_LORA * 2u);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 3: wq_b (local heads): q [16 heads][512] FP32 in SUB_BUF everywhere.
    ++g_round;
    seq = g_round;
    constexpr uint32_t kQb = TT_DS41_HEADS_CHIP * TT_DS41_HEAD_DIM / 16u;    // 512 strips
    if (helper) {
        ds41_mv_helpers(a.wqb_dram, TT_DS41_Q_LORA, kQb, TT_Q38_WFMT_BFP8, a.wqb_sb, TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, kQb,
                        TT_BM_L1_SUB_BUF_ADDR, true);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(g_cfg.num_helpers, seq);
        mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_SUB_BUF_ADDR, kQb * 64u);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // 4: helper (head h / 7, part h % 7): the flash partial over its window rows -> the root.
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
        const uint32_t n = ds41_window_slots(a.pos, slots);
        uint32_t first = 0u, count = 0u;
        ds41_attn_part_rows(n, part, first, count);
        for (uint32_t j = 0u; j < count; ++j) {
            const uint32_t s = slots[first + j];
            noc_read_async(g_cfg.dram_coord[s & 7u], a.ring_dram + (s >> 3) * 1024u, TT_DS41_L1_ATT_KV_ADDR + j * 1024u, 1024u,
                           ID_SYNC);
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        ds41_attn_partial(q, (const uint16_t *)TT_DS41_L1_ATT_KV_ADDR, count, kScale, (float *)TT_DS41_L1_ATT_PART_ADDR);
        round_contribute(TT_DS41_L1_ATT_PART_ADDR, TT_DS41_L1_ATT_ROOT_PARTS_ADDR + hh * (TT_DS41_ATTN_PART_FLOATS * 4u),
                         TT_DS41_ATTN_PART_FLOATS * 4u, hh, seq);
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
        constexpr uint32_t kPartBytes = TT_DS41_ATTN_PART_FLOATS * 4u;
        noc_read_async(g_cfg.root_noc0, TT_DS41_L1_ATT_ROOT_PARTS_ADDR + head * TT_DS41_ATTN_PARTS * kPartBytes,
                       TT_DS41_L1_ATT_PARTS_ADDR, TT_DS41_ATTN_PARTS * kPartBytes, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        float *o = (float *)TT_DS41_L1_ATT_OUT_ADDR;
        ds41_attn_merge((const float *)TT_DS41_L1_ATT_PARTS_ADDR, TT_DS41_ATTN_PARTS,
                        misc[TT_DS41_ATT_MISC_SINK + c * TT_DS41_HEADS_CHIP + head], cs, o);
        uint16_t *ob = (uint16_t *)TT_DS41_L1_ATT_OUT_ADDR;                   // in place: element d is read before 2 d + 1 is written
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

    // 6: wo_a (2 local groups of 8 heads: strips 0..63 read heads 0..7, 64..127 heads 8..15), gathered -> [chip][128][16] FP32.
    ++g_round;
    seq = g_round;
    constexpr uint32_t kOa = TT_DS41_O_GROUPS_CHIP * TT_DS41_O_LORA / 16u;  // 128 strips
    constexpr uint32_t kOaStride = kOa * 64u;
    if (helper) {
        ds41_mv_helpers(a.woa_dram, TT_DS41_HEADS_CHIP / TT_DS41_O_GROUPS_CHIP * TT_DS41_HEAD_DIM, kOa, TT_Q38_WFMT_BFP8, a.woa_sb,
                        TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR + 8192u, kOa / 2u, TT_BM_L1_SUB_BUF_ADDR + c * kOaStride, true);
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
    constexpr uint32_t kOb = TT_DS41_DIM_CHIP / 16u;                         // 80 strips
    constexpr uint32_t kObStride = kOb * 64u;
    if (helper) {
        const float *src = (const float *)TT_BM_L1_SUB_BUF_ADDR;
        uint16_t *dst = (uint16_t *)TT_BM_L1_X_ACT_ADDR;
        for (uint32_t i = 0u; i < TT_DS41_O_GROUPS * TT_DS41_O_LORA; ++i) {
            dst[i] = q38_f32_to_bf16(src[i]);
        }
        ds41_mv_helpers(a.wob_dram, TT_DS41_O_GROUPS * TT_DS41_O_LORA, kOb, TT_Q38_WFMT_BFP8, a.wob_sb, TT_BM_L1_X_ACT_ADDR,
                        TT_BM_L1_X_ACT_ADDR, kOb, TT_BM_L1_SUB_BUF_ADDR + c * kObStride, true);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, kObStride, seq);
    } else {
        wait_round(seq);
    }
}
