// tt-strata Q-D D3-4: one token through DeepSeek-V4.1-Flash on the device (docs/tt/deepseek-lab.md "D3-0", "D3-4"): the embedding
// row into the 4 mHC streams, then per layer [the Engram add], mHC pre -> attention -> mHC post, mHC pre -> MoE (+ the CPU lane) ->
// mHC post; then the final collapse, the head and the greedy token. The ops are ds41_mhc.h, ds41_attn.h, ds41_moe.h and
// ds41_tail.h, each checked bit-exact against its host proxy (D3-3). The host writes the token's inputs (the embedding row, the
// Engram rows) and the model's descriptors into DRAM (ds41_engine.h); this file only reads them.
// Included by brisc_ds41_bm.cpp inside namespace ds41bm.
#pragma once

#include "ds41_desc.h"


static inline const Ds41GlobalDesc &ds41_gdesc() {
    return *(const Ds41GlobalDesc *)TT_BM_L1_LAYERS_ADDR;
}

static inline const Ds41LayerDesc &ds41_ldesc(uint32_t l) {
    return ((const Ds41LayerDesc *)(TT_BM_L1_LAYERS_ADDR + 256u))[l];
}

// D4b: offset a layer's persistent KV / ring / compressor-state DRAM addresses to user slot `slot` (0..3).
static inline void ds41_patch_slot_kv(Ds41AttnDesc &a, const Ds41GlobalDesc &g, uint32_t slot) {
    if (slot == 0u) return;
    a.ring_dram += slot * g.slot_ring_stride;
    if (a.ckv_dram != 0u) a.ckv_dram += slot * (a.ratio == 2u ? g.slot_ckv_r2 : g.slot_ckv_r1);
    if (a.ik_dram != 0u) a.ik_dram += slot * (a.ratio == 2u ? g.slot_ik_r2 : g.slot_ik_r1);
    if (a.state_dram != 0u) a.state_dram += slot * g.slot_state_stride;
}

// Root: read `bytes` from DRAM channel 0 into L1 and multicast them to the same address on every core; one round.
static void ds41_root_load_mcast(uint32_t dram, uint32_t l1, uint32_t bytes) {
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        noc_read_async(g_cfg.dram_coord[0], dram, l1, bytes, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        mcast_all_src_dst(l1, l1, bytes);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
}

// Root: the mHC sub-block's base / scale and the eps values into TT_DS41_L1_MHC_MISC_ADDR (ds41_mhc_pre reads them there).
static inline void ds41_root_mhc_misc(uint32_t dram, float eps, float hc_eps) {
    if (g_cfg.core_idx == 0u) {
        noc_read_async(g_cfg.dram_coord[0], dram, TT_DS41_L1_MHC_MISC_ADDR, 128u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        float *misc = (float *)TT_DS41_L1_MHC_MISC_ADDR;
        misc[TT_DS41_HC_MIX + 3u] = eps;
        misc[TT_DS41_HC_MIX + 4u] = hc_eps;
    }
}

// Owners: write their state to dst ([4][5120] F32, channel 0); one round.
static void ds41_dump_state(uint32_t dst) {
    ++g_round;
    const uint32_t seq = g_round;
    if (ds41_mhc_is_owner()) {
        const uint32_t o = g_cfg.helper_idx;
        for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
            noc_write_async(g_cfg.dram_coord[0], dst + (j * TT_DS41_DIM + o * TT_DS41_MHC_DIMS) * 4u, TT_DS41_L1_MHC_H_ADDR + j * 256u,
                            256u, ID_SYNC);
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

// Owners: write hc_mean(h) entering target layer slot `tap_idx` (0..2 for layers 37..39) to dst ([3][5120] F32, ch 0); one round.
static void ds41_fwd_capture_tap(uint32_t dst, uint32_t tap_idx) {
    ++g_round;
    const uint32_t seq = g_round;
    if (ds41_mhc_is_owner()) {
        const uint32_t o = g_cfg.helper_idx;
        const float *h = (const float *)TT_DS41_L1_MHC_H_ADDR;
        float *buf = (float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
        for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
            buf[d] = 0.25f * (h[d] + h[TT_DS41_MHC_DIMS + d] + h[2u * TT_DS41_MHC_DIMS + d] + h[3u * TT_DS41_MHC_DIMS + d]);
        }
        FENCE_L1();
        noc_write_async(g_cfg.dram_coord[0], dst + (tap_idx * TT_DS41_DIM + o * TT_DS41_MHC_DIMS) * 4u, TT_DS41_L1_GEN_SCRATCH_ADDR,
                        256u, ID_SYNC);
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

[[gnu::noinline]] static void ds41_forward(const BmCmd &cmd, volatile BmStatus &st) {
    const bool root = g_cfg.core_idx == 0u;
    const bool owner = ds41_mhc_is_owner();
    const uint32_t o = g_cfg.helper_idx;
    // the descriptors (root reads, patches pos / flags, multicasts) and this token's RoPE rows (root)
    ++g_round;
    if (root) {
        noc_read_async(g_cfg.dram_coord[0], cmd.arg0, TT_BM_L1_LAYERS_ADDR, TT_DS41_FWD_DESC_BYTES, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        auto *gw = (uint32_t *)TT_BM_L1_LAYERS_ADDR;
        gw[1] = cmd.arg1;
        gw[2] = cmd.arg2;
        const Ds41GlobalDesc &g0 = ds41_gdesc();
        if (g0.rope_yarn_dram == 0u) {
            // Phase 2B: host-computed per-step RoPE [plain(pos), yarn(pos), yarn(max(pos-1,0))] = 768 B on ch0 (zero DRAM scaling to 1M)
            noc_read_async(g_cfg.dram_coord[0], g0.rope_plain_dram, TT_DS41_L1_ROPE_ADDR, 768u, ID_SYNC);
        } else {
            const uint32_t p = cmd.arg1, pm = (p == 0u) ? 0u : p - 1u;
            noc_read_async(g_cfg.dram_coord[p & 7u], g0.rope_plain_dram + (p >> 3) * 256u, TT_DS41_L1_ROPE_ADDR, 256u, ID_SYNC);
            noc_read_async(g_cfg.dram_coord[p & 7u], g0.rope_yarn_dram + (p >> 3) * 256u, TT_DS41_L1_ROPE_ADDR + 256u, 256u, ID_SYNC);
            noc_read_async(g_cfg.dram_coord[pm & 7u], g0.rope_yarn_dram + (pm >> 3) * 256u, TT_DS41_L1_ROPE_ADDR + 512u, 256u, ID_SYNC);
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        mcast_all_src_dst(TT_BM_L1_LAYERS_ADDR, TT_BM_L1_LAYERS_ADDR, TT_DS41_FWD_DESC_BYTES);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    const Ds41GlobalDesc &g = ds41_gdesc();
    const uint32_t pos = g.pos;
    const uint32_t t0 = wall_clock_lo();
    // the embedding row into all 4 streams; the first attention's pre-mix is copy 0
    if (owner) {
        noc_read_async(g_cfg.dram_coord[0], g.embed_in_dram + o * TT_DS41_MHC_DIMS * 4u, TT_DS41_L1_MHC_H_ADDR, 256u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        float *h = (float *)TT_DS41_L1_MHC_H_ADDR;
        for (uint32_t j = 1u; j < TT_DS41_HC; ++j) {
            for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
                h[j * TT_DS41_MHC_DIMS + d] = h[d];
            }
        }
        float *pre = (float *)TT_DS41_L1_MHC_PRE_ADDR;
        pre[0] = 1.0f;
        pre[1] = pre[2] = pre[3] = 0.0f;
    }
    ds41_prof(DS41_PD_START);
    for (uint32_t l = 0u; l < g.n_layers; ++l) {
        const Ds41LayerDesc &ld = ds41_ldesc(l);
        ds41_prof_row(l);
        for (uint32_t k = 0u; k < 2u; ++k) {
            if (l == g.engram_layer[k]) {
                ds41_root_load_mcast(g.engram_misc_dram[k], TT_DS41_L1_ATT_MISC_ADDR, 64u);
                ds41_root_load_mcast(g.engram_in_dram + k * TT_DS41_ENGRAM_IN * 2u, TT_BM_L1_X_ACT_ADDR, TT_DS41_ENGRAM_IN * 2u);
                const Ds41TailDesc ed = *(const Ds41TailDesc *)TT_DS41_L1_ATT_MISC_ADDR;
                ds41_engram(ed);
                ds41_prof(DS41_PD_ENGRAM);
            }
        }
        if ((g.flags & TT_DS41_FWD_TAPS) != 0u && g.tap_dram != 0u && l >= 37u && l <= 39u) {
            ds41_fwd_capture_tap(g.tap_dram, l - 37u);
        }
        // attention
        if (owner) {
            ds41_mhc_owner_load(ld.fn_attn_dram, ld.attn_norm_dram);
        }
        ds41_root_mhc_misc(ld.mhc_attn_dram, g.eps, g.hc_eps);
        ds41_mhc_pre(g.hc_iters);
        ds41_prof(DS41_PD_MHC_A);
        ++g_round;
        if (root) {                                                      // the layer's attention misc, its pos and cos / sin patched
            noc_read_async(g_cfg.dram_coord[0], ld.attn_misc_dram, TT_DS41_L1_ATT_MISC_ADDR, 16384u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            auto *mw = (uint32_t *)TT_DS41_L1_ATT_MISC_ADDR;
            Ds41AttnDesc &ad = *(Ds41AttnDesc *)TT_DS41_L1_ATT_MISC_ADDR;
            ds41_patch_slot_kv(ad, g, (cmd.flags >> TT_DS41_CMD_SLOT_SHIFT) & TT_DS41_CMD_SLOT_MASK);
            mw[9] = pos;                                                  // Ds41AttnDesc::pos
            const bool cmp = (ad.flags & TT_DS41_ATT_COMPRESSED) != 0u;
            const uint32_t *csp = (const uint32_t *)(TT_DS41_L1_ROPE_ADDR + (cmp ? 256u : 0u));
            const uint32_t *csg = (const uint32_t *)(TT_DS41_L1_ROPE_ADDR + (ad.ratio == 2u ? 512u : 256u));
            for (uint32_t i = 0u; i < TT_DS41_ROPE_DIM; ++i) {
                mw[TT_DS41_ATT_MISC_CSP + i] = csp[i];
                mw[TT_DS41_ATT_MISC_CSG + i] = csg[i];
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
            ds41_attn_layer(ad);
        }
        if (owner) {
            ds41_mhc_post_owner(TT_BM_L1_SUB_BUF_ADDR + o * TT_DS41_MHC_DIMS * 4u);
        }
        // MoE
        if (owner) {
            ds41_mhc_owner_load(ld.fn_ffn_dram, ld.ffn_norm_dram);
        }
        ds41_root_mhc_misc(ld.mhc_ffn_dram, g.eps, g.hc_eps);
        ds41_mhc_pre(g.hc_iters);
        ds41_prof(DS41_PD_MHC_F);
        ds41_root_load_mcast(ld.moe_misc_dram, TT_DS41_L1_ATT_MISC_ADDR, 4096u);
        ds41_prof(DS41_PD_MOE_MISC);
        {
            const Ds41MoeDesc md = *(const Ds41MoeDesc *)TT_DS41_L1_ATT_MISC_ADDR;
            const bool lane = (g.flags & TT_DS41_FWD_LANE) != 0u;
            const uint64_t lane_host = lane ? ((uint64_t(g.lane_rec_host_hi) << 32) | g.lane_rec_host_lo) : 0ull;
            ds41_moe_layer(md, (const float *)TT_DS41_L1_ATT_MISC_ADDR + TT_DS41_MOE_MISC_BIAS, lane ? g.lane_rec_dram : 0u,
                           (cmd.seq << 6) | l, l, lane_host);
        }
        if (owner) {
            ds41_mhc_post_owner(TT_BM_L1_SUB_BUF_ADDR + o * TT_DS41_MHC_DIMS * 4u);
        }
        if (g.flags & TT_DS41_FWD_DUMP) {
            ds41_dump_state(g.dump_dram + l * TT_DS41_HC * TT_DS41_DIM * 4u);
            ds41_prof(DS41_PD_DUMP);
        }
    }
    ds41_prof_row(TT_DS41_PROF_OUTSIDE);
    if (g.flags & TT_DS41_FWD_HEAD) {
        ds41_root_load_mcast(g.tail_misc_dram, TT_DS41_L1_ATT_MISC_ADDR, 64u);
        const Ds41TailDesc td = *(const Ds41TailDesc *)TT_DS41_L1_ATT_MISC_ADDR;
        float best = 0.0f;
        const uint32_t tok = ds41_head(td, best, (g.flags & TT_DS41_FWD_LOGITS_BF16) != 0u);
        if (root) {
            st.top1_tok[0] = int32_t(tok);
            st.top1_logit[0] = best;
        }
    }
    ds41_prof(DS41_PD_HEAD);
    if (root) {
        st.total_cycles = wall_clock_lo() - t0;
    }
}
