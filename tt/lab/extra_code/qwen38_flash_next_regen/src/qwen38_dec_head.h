// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dedicated B=1 Embedding loader, L1-history PLE (Layer 1), and 112-helper 476 GB/s LM Head
// with on-device top-1 + top-32 reduction for `brisc_qwen38_decode.cpp`.
#pragma once

#include "qwen38_dec_moe.h"
#include "qwen38_dec_ple_sfpu.h"

namespace q38dec {

struct DecWorkerTop {
    float top1_val;
    int32_t top1_tok;
    float lse_m;
    float lse_s;
    float top32_val[32];
    int32_t top32_tok[32];
};
static_assert(sizeof(DecWorkerTop) == 272u);
static_assert(TT_DEC_MAX_HELPERS * sizeof(DecWorkerTop) <= 32768u);

static inline int32_t dec_f32_sort_key(float x) {
    uint32_t u = q38_f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u)
        return int32_t(0x80000000u);
    if (u == 0x80000000u)
        u = 0u;
    return int32_t(u ^ (uint32_t(int32_t(u) >> 31) >> 1));
}

static inline bool dec_top_better(float va, int32_t ta, float vb, int32_t tb) {
    return (va > vb) || (va == vb && ta < tb);
}

static inline void dec_lse_merge(float &ma, float &sa, float mb, float sb, float inv_t) {
    if (sb == 0.0f)
        return;
    if (sa == 0.0f) {
        ma = mb;
        sa = sb;
        return;
    }
    if (mb > ma) {
        const float d = (ma - mb) * inv_t;
        sa = sb + ((d > -25.0f) ? (sa * q38_expf(d)) : 0.0f);
        ma = mb;
    } else {
        const float d = (mb - ma) * inv_t;
        if (d > -25.0f)
            sa += sb * q38_expf(d);
    }
}

static inline void dec_top32_insert(float vals[32], int32_t toks[32], float v, int32_t t) {
    if (!dec_top_better(v, t, vals[31], toks[31])) {
        return;
    }
    uint32_t pos = 31u;
    while (pos > 0u && dec_top_better(v, t, vals[pos - 1u], toks[pos - 1u])) {
        vals[pos] = vals[pos - 1u];
        toks[pos] = toks[pos - 1u];
        --pos;
    }
    vals[pos] = v;
    toks[pos] = t;
}

static inline void dec_top32_insert_key(float vals[32], int32_t toks[32], int32_t keys[32], float v, int32_t kv,
                                        int32_t t) {
    uint32_t pos = 31u;
    while (pos > 0u && (kv > keys[pos - 1u] || (kv == keys[pos - 1u] && t < toks[pos - 1u]))) {
        vals[pos] = vals[pos - 1u];
        toks[pos] = toks[pos - 1u];
        keys[pos] = keys[pos - 1u];
        --pos;
    }
    vals[pos] = v;
    toks[pos] = t;
    keys[pos] = kv;
}

static inline void ple_reset_l1_hist() {
    if (!g_cfg.is_lead) {
        return;
    }
    const uint32_t streams =
        (g_cfg.num_leads >= 4u) ? (g_cfg.core_idx < 4u ? 1u : 0u) : (g_cfg.core_idx == 0u ? 4u : 0u);
    auto *p = (uint32_t *)TT_DEC_L1_EXTRA_ADDR;
    for (uint32_t i = 0u; i < streams * (TT_Q38_PLE_CONV_SLOTS * TT_Q38_DIM / 2u); ++i) {
        p[i] = 0u;
    }
}

static inline void dec_load_embed_to_hres(const DecGlobalDesc &gd, int32_t token_id, bool host_embed) {
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        if (!host_embed && gd.embed_dram_addr != 0u) {
            const uint32_t tok = uint32_t(token_id);
            noc_read_sync(g_cfg.dram_coord[tok & 7u], gd.embed_dram_addr + (tok >> 3) * (TT_Q38_DIM * 2u),
                          TT_DEC_L1_X_ACT_ADDR, TT_Q38_DIM * 2u);
        }
        mcast_all_src_dst(TT_DEC_L1_X_ACT_ADDR, TT_DEC_L1_X_ACT_ADDR, TT_Q38_DIM * 2u);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    gr_init_hres_from_bf16(TT_DEC_L1_X_ACT_ADDR);
}

// Run Layer 1 PLE (host wrote 5120 B PLE embedding to Chip 0 Root's TT_DEC_L1_PLE_EMB_ADDR!).
// First applies pending Layer 0 MoE GR Write (`do_write`) to H_res[0..3], then adds PLE!
[[gnu::noinline]] static void run_ple_step(const DecPleDesc &ple, uint32_t pos, bool do_write, const float prev_inj[4],
                                           uint32_t ple_wait_seq = 0u) {
    const uint32_t r_bcast = ++g_round;
    constexpr uint32_t kSb = TT_Q38_DIM * 17u;
    const uint32_t key_strips = 640u / g_cfg.num_chips; // 160/chip (4ch) or 640 (1ch)
    const uint32_t val_strips = 160u / g_cfg.num_chips; // 40/chip (4ch) or 160 (1ch)
    const uint32_t k_chunks = key_strips / 160u;        // 1 on 4ch, 4 on 1ch

    if (g_cfg.is_lead) {
        if (do_write) {
            if (g_cfg.num_leads >= 8u) {
                const uint32_t s = g_cfg.core_idx & 3u;
                const uint32_t half = g_cfg.core_idx >> 2;
                const float cf = 2.0f * q38_sigmoid(0.25f * prev_inj[s]);
                (void)sfpu_gr_write_half_sumsq(TT_DEC_L1_LEAD_HRES_ADDR, TT_DEC_L1_X_ACT_ADDR + half * 2560u, cf, true,
                                               TT_DEC_L1_LEAD_HRES_ADDR + 0xA000u);
            } else if (g_cfg.num_leads >= 4u) {
                if (g_cfg.core_idx < 4u) {
                    const float cf = 2.0f * q38_sigmoid(0.25f * prev_inj[g_cfg.core_idx]);
                    (void)sfpu_gr_write_and_sumsq(TT_DEC_L1_LEAD_HRES_ADDR, TT_DEC_L1_X_ACT_ADDR, cf, true,
                                                  TT_DEC_L1_LEAD_HRES_ADDR + 0xA000u);
                }
            } else if (g_cfg.core_idx == 0u) {
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const float cf = 2.0f * q38_sigmoid(0.25f * prev_inj[s]);
                    (void)sfpu_gr_write_and_sumsq(TT_DEC_L1_LEAD_HRES_ADDR + s * TT_Q38_DIM * 4u, TT_DEC_L1_X_ACT_ADDR,
                                                  cf, true, TT_DEC_L1_SCRATCH_ADDR + 0x4000u);
                }
            }
        }
        if (g_cfg.core_idx == 0u) {
            uint32_t b_bytes[TT_DEC_MAX_CHIPS]{};
            b_bytes[0] = TT_Q38_DIM * 2u;
            if (g_cfg.chip_idx == 0u) {
                if (ple_wait_seq != 0u) {
                    wait_exact(TT_DEC_L1_PLE_SEQ_ADDR, ple_wait_seq);
                }
                auto *d = (uint32_t *)TT_DEC_L1_ROUND_STAGE_ADDR;
                const auto *s = (const uint32_t *)TT_DEC_L1_PLE_EMB_ADDR;
                for (uint32_t i = 0u; i < TT_Q38_DIM / 2u; ++i) {
                    d[i] = s[i];
                }
            }
            round_exchange(TT_DEC_L1_X_ACT_ADDR, b_bytes, r_bcast);
            round_release(r_bcast);
        }
        for (uint32_t ck = 0u; ck < k_chunks; ++ck) {
            const uint32_t rk = ++g_round;
            if (g_cfg.core_idx == 0u) {
                round_gather_equal(160u, TT_DEC_L1_GR_NORM_ADDR + ck * 5120u, 160u * 32u, rk);
            }
        }
        const uint32_t rv = ++g_round;
        if (g_cfg.core_idx == 0u) {
            round_gather_equal(val_strips, TT_DEC_L1_X_ACT_ADDR, val_strips * 32u, rv);
            wait_round(rv);
        } else {
            wait_round(rv);
        }

        const uint32_t r_done = ++g_round;
        if (g_cfg.num_leads >= 8u) {
            const uint32_t s = g_cfg.core_idx & 3u;
            const uint32_t half = g_cfg.core_idx >> 2;
            if (half == 1u) {
                post_sequenced(g_cfg.lead_coords[s], TT_DEC_L1_LEAD_HRES_ADDR + 5120u, TT_DEC_L1_LEAD_HRES_ADDR, 5120u,
                               TT_DEC_L1_HANDOFF_ADDR + s * 16u, r_done);
                wait_exact(TT_DEC_L1_HANDOFF_ADDR + (4u + s) * 16u, r_done);
                round_contribute(0u, 0u, 0u, 4u + s, r_done);
            } else {
                wait_exact(TT_DEC_L1_HANDOFF_ADDR + s * 16u, r_done);
                ple_sfpu_update_stream(ple, s, pos, TT_DEC_L1_LEAD_HRES_ADDR, TT_DEC_L1_EXTRA_ADDR,
                                       TT_DEC_L1_GR_NORM_ADDR + s * 5120u, TT_DEC_L1_X_ACT_ADDR);
                post_sequenced(g_cfg.lead_coords[s + 4u], TT_DEC_L1_LEAD_HRES_ADDR, TT_DEC_L1_LEAD_HRES_ADDR + 5120u,
                               5120u, TT_DEC_L1_HANDOFF_ADDR + (4u + s) * 16u, r_done);
                if (s > 0u) {
                    round_contribute(0u, 0u, 0u, s, r_done);
                }
            }
            if (g_cfg.core_idx == 0u) {
                for (uint32_t l = 1u; l < 8u; ++l) {
                    wait_exact(TT_DEC_L1_ROUND_SEQ_ADDR + l * 16u, r_done);
                }
                round_release(r_done);
            } else {
                wait_round(r_done);
            }
        } else if (g_cfg.num_leads >= 4u) {
            if (g_cfg.core_idx < 4u) {
                const uint32_t s = g_cfg.core_idx;
                ple_sfpu_update_stream(ple, s, pos, TT_DEC_L1_LEAD_HRES_ADDR, TT_DEC_L1_EXTRA_ADDR,
                                       TT_DEC_L1_GR_NORM_ADDR + s * 5120u, TT_DEC_L1_X_ACT_ADDR);
                if (s > 0u) {
                    round_contribute(0u, 0u, 0u, s, r_done);
                }
            }
            if (g_cfg.core_idx == 0u) {
                for (uint32_t s = 1u; s < 4u; ++s) {
                    wait_exact(TT_DEC_L1_ROUND_SEQ_ADDR + s * 16u, r_done);
                }
                round_release(r_done);
            } else {
                wait_round(r_done);
            }
        } else if (g_cfg.core_idx == 0u) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                ple_sfpu_update_stream(ple, s, pos, TT_DEC_L1_LEAD_HRES_ADDR + s * TT_Q38_DIM * 4u,
                                       TT_DEC_L1_EXTRA_ADDR + s * 46080u, TT_DEC_L1_GR_NORM_ADDR + s * 5120u,
                                       TT_DEC_L1_X_ACT_ADDR);
            }
            round_release(r_done);
        }
        return;
    }

    // Helpers compute key_proj (160 strips/chunk) then val_proj (val_strips)!
    wait_round(r_bcast);
    const uint32_t h = g_cfg.helper_idx;
    const uint32_t nh = g_cfg.num_helpers;
    mvmul_setup_row1(TT_Q38_WFMT_BFP8, TT_Q38_DIM / 16u, TT_DEC_L1_X_ACT_ADDR, false);
    for (uint32_t ck = 0u; ck < k_chunks; ++ck) {
        const uint32_t rk = ++g_round;
        for (uint32_t ls = h, it = 0u; ls < 160u; ls += nh, ++it) {
            const uint32_t gs = ck * 160u + ls;
            noc_read_sync(g_cfg.dram_coord[gs & 7u], ple.key_proj_addr + (gs >> 3) * kSb, TT_DEC_L1_W_STAGE_ADDR, kSb);
            const uint32_t out_l1 = TT_DEC_L1_SCRATCH_ADDR + (it & 15u) * 64u;
            mvmul_strip_row1<false>(TT_DEC_L1_W_STAGE_ADDR, out_l1, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP8);
            round_contribute(out_l1, TT_DEC_L1_ROUND_STAGE_ADDR + ls * 32u, 32u, ls, rk);
        }
        wait_round(rk);
    }
    const uint32_t rv = ++g_round;
    for (uint32_t ls = h, it = 0u; ls < val_strips; ls += nh, ++it) {
        noc_read_sync(g_cfg.dram_coord[ls & 7u], ple.val_proj_addr + (ls >> 3) * kSb, TT_DEC_L1_W_STAGE_ADDR, kSb);
        const uint32_t out_l1 = TT_DEC_L1_SCRATCH_ADDR + (it & 15u) * 64u;
        mvmul_strip_row1<false>(TT_DEC_L1_W_STAGE_ADDR, out_l1, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP8);
        round_contribute(out_l1, TT_DEC_L1_ROUND_STAGE_ADDR + ls * 32u, 32u, ls, rv);
    }
    wait_round(rv);
    const uint32_t r_done = ++g_round;
    wait_round(r_done);
}

static inline void lm_head_prefetch_first(const DecGlobalDesc &gd) {
    if (!g_cfg.is_lead && g_cfg.helper_idx < gd.lm_head_strips) {
        constexpr uint32_t kSb = TT_Q38_DIM * 17u;
        const uint32_t h = g_cfg.helper_idx;
        noc_read_async(g_cfg.dram_coord[h & 7u], gd.lm_head_addr + (h >> 3) * kSb, TT_DEC_L1_W_PREFETCH_ADDR, kSb,
                       ID_PREFETCH);
    }
}

// 112-helper 476 GB/s/chip BFP8-LoFi LM Head with exact device-side ShardedStripMask penalties,
// fast integer-key top-32 + optional full-vocab LSE reduction, and 1 PCIe round!
[[gnu::noinline]] static void run_lm_head_step(const DecGlobalDesc &gd, const DecCmd &cmd, bool prefetched,
                                               bool dump_logits, volatile DecStatus &st) {
    const uint32_t r_top = ++g_round;
    constexpr uint32_t kSb = TT_Q38_DIM * 17u;
    const bool has_pres = ((cmd.flags & TT_DEC_FLAG_PEN_PRESENCE) != 0u) && (gd.gen_mask_dram_addr != 0u);
    const bool has_rep = ((cmd.flags & TT_DEC_FLAG_PEN_REPETITION) != 0u) && (gd.ctx_mask_dram_addr != 0u);
    const bool has_gram = ((cmd.flags & TT_DEC_FLAG_GRAMMAR_MASK) != 0u) && (gd.grammar_mask_dram_addr != 0u);
    const bool need_lse = (cmd.flags & TT_DEC_FLAG_NEED_LSE) != 0u;
    const float pres_pen = q38_u32_to_f32(cmd.arg0);
    const float rep_pen = q38_u32_to_f32(cmd.arg1);
    const float inv_rep_pen = q38_u32_to_f32(cmd.arg2);
    const float inv_t = q38_u32_to_f32(cmd.arg3);

    if (g_cfg.is_lead) {
        if (g_cfg.core_idx == 0u) {
            const uint32_t n_col =
                (g_cfg.num_helpers >= 64u && (g_cfg.num_helpers % 8u) == 0u) ? 8u : g_cfg.num_helpers;
            round_collect(n_col, r_top);
            DecWorkerTop chip_top = *(const DecWorkerTop *)TT_DEC_L1_ROUND_STAGE_ADDR;
            for (uint32_t wi = 1u; wi < n_col; ++wi) {
                const auto &src = *(const DecWorkerTop *)(TT_DEC_L1_ROUND_STAGE_ADDR + wi * sizeof(DecWorkerTop));
                if (dec_top_better(src.top1_val, src.top1_tok, chip_top.top1_val, chip_top.top1_tok)) {
                    chip_top.top1_val = src.top1_val;
                    chip_top.top1_tok = src.top1_tok;
                }
                if (need_lse) {
                    dec_lse_merge(chip_top.lse_m, chip_top.lse_s, src.lse_m, src.lse_s, inv_t);
                }
                for (uint32_t i = 0u; i < 32u; ++i) {
                    if (src.top32_val[i] < chip_top.top32_val[31]) {
                        break;
                    }
                    dec_top32_insert(chip_top.top32_val, chip_top.top32_tok, src.top32_val[i], src.top32_tok[i]);
                }
            }
            *(DecWorkerTop *)TT_DEC_L1_ROUND_STAGE_ADDR = chip_top;
            uint32_t t_bytes[TT_DEC_MAX_CHIPS];
            for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
                t_bytes[c] = sizeof(DecWorkerTop);
            }
            round_exchange(TT_DEC_L1_SUB_BUF_ADDR, t_bytes, r_top);
            round_release(r_top);
            wait_round(r_top);

            DecWorkerTop glob = *(const DecWorkerTop *)TT_DEC_L1_SUB_BUF_ADDR;
            for (uint32_t c = 1u; c < g_cfg.num_chips; ++c) {
                const auto &src = *(const DecWorkerTop *)(TT_DEC_L1_SUB_BUF_ADDR + c * sizeof(DecWorkerTop));
                if (dec_top_better(src.top1_val, src.top1_tok, glob.top1_val, glob.top1_tok)) {
                    glob.top1_val = src.top1_val;
                    glob.top1_tok = src.top1_tok;
                }
                if (need_lse) {
                    dec_lse_merge(glob.lse_m, glob.lse_s, src.lse_m, src.lse_s, inv_t);
                }
                for (uint32_t i = 0u; i < 32u; ++i) {
                    if (src.top32_val[i] < glob.top32_val[31]) {
                        break;
                    }
                    dec_top32_insert(glob.top32_val, glob.top32_tok, src.top32_val[i], src.top32_tok[i]);
                }
            }
            st.top1_tok = glob.top1_tok;
            st.top1_logit = glob.top1_val;
            for (uint32_t i = 0u; i < 32u; ++i) {
                st.top32.tokens[i] = glob.top32_tok[i];
                st.top32.logits[i] = glob.top32_val[i];
            }
            st.lse_m = glob.lse_m;
            st.lse_s = glob.lse_s;
        } else {
            wait_round(r_top);
        }
        return;
    }

    const uint32_t h = g_cfg.helper_idx;
    const uint32_t nh = g_cfg.num_helpers;
    const bool by_ch = (nh >= 64u && (nh % 8u) == 0u);
    const uint32_t total = gd.lm_head_strips;
    const uint32_t count = (total > h) ? ((total - 1u - h) / nh + 1u) : 0u;
    const uint32_t vocab_base = g_cfg.chip_idx * total * 16u;

    const uint32_t per_ch_u16 = ((total + 7u) / 8u + 31u) & ~31u;
    const uint32_t mask_ch_b = per_ch_u16 * 2u;
    const uint32_t gen_mask_l1 = TT_DEC_L1_SCRATCH_ADDR + 0x04000u;
    const uint32_t ctx_mask_l1 = TT_DEC_L1_SCRATCH_ADDR + 0x0C000u;
    const uint32_t gram_mask_l1 = TT_DEC_L1_SCRATCH_ADDR + 0x14000u;
    bool mask_pending = false;
    if (count > 0u && (has_pres || has_rep || has_gram)) {
        if (by_ch) {
            const uint32_t ch = h & 7u;
            if (has_pres)
                noc_read_async(g_cfg.dram_coord[ch], gd.gen_mask_dram_addr, gen_mask_l1, mask_ch_b, ID_SYNC);
            if (has_rep)
                noc_read_async(g_cfg.dram_coord[ch], gd.ctx_mask_dram_addr, ctx_mask_l1, mask_ch_b, ID_SYNC);
            if (has_gram)
                noc_read_async(g_cfg.dram_coord[ch], gd.grammar_mask_dram_addr, gram_mask_l1, mask_ch_b, ID_SYNC);
        } else {
            uint32_t infl = 0u;
            auto rd_m = [&](uint32_t c, uint32_t daddr, uint32_t l1) {
                noc_read_async(g_cfg.dram_coord[c], daddr, l1, mask_ch_b, ID_SYNC);
                if (++infl == 8u) {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    infl = 0u;
                }
            };
            for (uint32_t c = 0u; c < 8u; ++c) {
                if (has_pres) rd_m(c, gd.gen_mask_dram_addr, gen_mask_l1 + c * mask_ch_b);
                if (has_rep) rd_m(c, gd.ctx_mask_dram_addr, ctx_mask_l1 + c * mask_ch_b);
                if (has_gram) rd_m(c, gd.grammar_mask_dram_addr, gram_mask_l1 + c * mask_ch_b);
            }
        }
        mask_pending = true;
    }

    DecWorkerTop wt{};
    wt.top1_val = -1e30f;
    wt.top1_tok = 0x7FFFFFFF;
    wt.lse_m = -1e30f;
    wt.lse_s = 0.0f;
    int32_t wt_keys[32];
    const int32_t k_init = dec_f32_sort_key(-1e30f);
    for (uint32_t i = 0u; i < 32u; ++i) {
        wt.top32_val[i] = -1e30f;
        wt.top32_tok[i] = 0x7FFFFFFF;
        wt_keys[i] = k_init;
    }
    int32_t k31 = k_init;

    if (count > 0u) {
        mvmul_setup_row1(TT_Q38_WFMT_BFP8, TT_Q38_DIM / 16u, TT_DEC_L1_X_ACT_ADDR, true);
        if (!prefetched) {
            noc_read_async(g_cfg.dram_coord[h & 7u], gd.lm_head_addr + (h >> 3) * kSb, TT_DEC_L1_W_STAGE_ADDR, kSb, 0u);
        }
        if (count > 1u) {
            const uint32_t s1 = h + nh;
            noc_read_async(g_cfg.dram_coord[s1 & 7u], gd.lm_head_addr + (s1 >> 3) * kSb,
                           TT_DEC_L1_W_STAGE_ADDR + TT_DEC_W_SLOT_STRIDE, kSb, 1u);
        }
        const auto *gen_m = (const uint16_t *)gen_mask_l1;
        const auto *ctx_m = (const uint16_t *)ctx_mask_l1;
        const auto *gram_m = (const uint16_t *)gram_mask_l1;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t s = h + i * nh;
            const uint32_t slot = i & 1u;
            uint32_t stage = TT_DEC_L1_W_STAGE_ADDR + slot * TT_DEC_W_SLOT_STRIDE;
            if (i == 0u && prefetched) {
                noc_wait_id(NOC0_BASE, ID_PREFETCH);
                stage = TT_DEC_L1_W_PREFETCH_ADDR;
            } else {
                noc_wait_id(NOC0_BASE, slot);
            }
            uint32_t nc = 0u, na = 0u, nb = 0u, nslot = slot;
            if (i + 2u < count) {
                const uint32_t ns = h + (i + 2u) * nh;
                nc = g_cfg.dram_coord[ns & 7u];
                na = gd.lm_head_addr + (ns >> 3) * kSb;
                nb = kSb;
                if (i == 0u && prefetched) {
                    nslot = 0u;
                }
            }
            if (i == 0u && prefetched && nb != 0u) {
                mvmul_strip_row1<false>(stage, TT_DEC_L1_SCRATCH_ADDR, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP8);
                noc_read_async(nc, na, TT_DEC_L1_W_STAGE_ADDR, nb, 0u);
            } else {
                mvmul_strip_row1<false>(stage, TT_DEC_L1_SCRATCH_ADDR, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP8, nc, na, nb,
                                        nslot);
            }
            if (mask_pending) {
                noc_wait_id(NOC0_BASE, ID_SYNC);
                FENCE();
                mask_pending = false;
            }
            const auto *y = (const float *)TT_DEC_L1_SCRATCH_ADDR;
            float y_pen[16];
            const float *yp = y;
            uint32_t am = 0xFFFFu;
            if (has_pres || has_rep || has_gram) {
                const uint32_t midx = by_ch ? (s >> 3) : ((s & 7u) * per_ch_u16 + (s >> 3));
                if (has_gram) {
                    am = uint32_t(gram_m[midx]);
                    if (am == 0u) {
                        if (dump_logits && gd.logits_dram_addr != 0u) {
                            noc_write_sync(g_cfg.dram_coord[s & 7u], gd.logits_dram_addr + (s >> 3) * 64u,
                                           TT_DEC_L1_SCRATCH_ADDR, 64u);
                        }
                        continue;
                    }
                }
                uint32_t cm = has_rep ? (uint32_t(ctx_m[midx]) & am) : 0u;
                uint32_t gm = has_pres ? (uint32_t(gen_m[midx]) & am) : 0u;
                if ((cm | gm) != 0u || am != 0xFFFFu) {
                    for (uint32_t l = 0u; l < 16u; ++l)
                        y_pen[l] = y[l];
                    while (cm != 0u) {
                        const uint32_t l = uint32_t(__builtin_ctz(cm));
                        cm &= cm - 1u;
                        const float v = y_pen[l];
                        y_pen[l] = (v > 0.0f) ? (v * inv_rep_pen) : (v * rep_pen);
                    }
                    while (gm != 0u) {
                        const uint32_t l = uint32_t(__builtin_ctz(gm));
                        gm &= gm - 1u;
                        y_pen[l] -= pres_pen;
                    }
                    uint32_t dm = (~am) & 0xFFFFu;
                    while (dm != 0u) {
                        const uint32_t l = uint32_t(__builtin_ctz(dm));
                        dm &= dm - 1u;
                        y_pen[l] = -1e30f;
                    }
                    yp = y_pen;
                }
            }
            const uint32_t tok0 = vocab_base + s * 16u;
            if (need_lse) {
                float sm = yp[0];
                for (uint32_t l = 1u; l < 16u; ++l) {
                    if (yp[l] > sm)
                        sm = yp[l];
                }
                if (wt.lse_s == 0.0f || (sm - wt.lse_m) * inv_t > -25.0f) {
                    float ss = 0.0f;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        const float d = (yp[l] - sm) * inv_t;
                        if (d > -25.0f)
                            ss += q38_expf(d);
                    }
                    dec_lse_merge(wt.lse_m, wt.lse_s, sm, ss, inv_t);
                }
            }
            for (uint32_t l = 0u; l < 16u; ++l) {
                if (has_gram && ((am & (1u << l)) == 0u))
                    continue;
                const float v = yp[l];
                const int32_t vk = dec_f32_sort_key(v);
                if (vk > k31 || (vk == k31 && int32_t(tok0 + l) < wt.top32_tok[31])) {
                    dec_top32_insert_key(wt.top32_val, wt.top32_tok, wt_keys, v, vk, int32_t(tok0 + l));
                    k31 = wt_keys[31];
                }
            }
            if (dump_logits && gd.logits_dram_addr != 0u) {
                noc_write_sync(g_cfg.dram_coord[s & 7u], gd.logits_dram_addr + (s >> 3) * 64u, TT_DEC_L1_SCRATCH_ADDR,
                               64u);
            }
        }
        wt.top1_val = wt.top32_val[0];
        wt.top1_tok = wt.top32_tok[0];
    }
    *(DecWorkerTop *)(TT_DEC_L1_SCRATCH_ADDR + 0x1000u) = wt;
    if (by_ch) {
        // 8-channel tree merge (14 helpers/ch -> 8 channel leaders -> Root merges only 8 x 32 -> ~5 us vs 65 us)!
        const uint32_t ch = h & 7u;
        const uint32_t sub = h >> 3;
        const uint32_t sub_cnt = nh >> 3;
        const uint32_t ldr_base = TT_DEC_L1_SCRATCH_ADDR + 0x2000u;
        if (sub != 0u) {
            post_sequenced(g_cfg.helper_coords[ch], ldr_base + sub * sizeof(DecWorkerTop),
                           TT_DEC_L1_SCRATCH_ADDR + 0x1000u, sizeof(DecWorkerTop), TT_DEC_L1_HANDOFF_ADDR + sub * 16u,
                           r_top);
        } else {
            for (uint32_t s = 1u; s < sub_cnt; ++s) {
                wait_exact(TT_DEC_L1_HANDOFF_ADDR + s * 16u, r_top);
                const auto &src = *(const DecWorkerTop *)(ldr_base + s * sizeof(DecWorkerTop));
                if (dec_top_better(src.top1_val, src.top1_tok, wt.top1_val, wt.top1_tok)) {
                    wt.top1_val = src.top1_val;
                    wt.top1_tok = src.top1_tok;
                }
                if (need_lse) {
                    dec_lse_merge(wt.lse_m, wt.lse_s, src.lse_m, src.lse_s, inv_t);
                }
                for (uint32_t i = 0u; i < 32u; ++i) {
                    if (src.top32_val[i] < wt.top32_val[31]) {
                        break;
                    }
                    dec_top32_insert(wt.top32_val, wt.top32_tok, src.top32_val[i], src.top32_tok[i]);
                }
            }
            *(DecWorkerTop *)(TT_DEC_L1_SCRATCH_ADDR + 0x1000u) = wt;
            round_contribute(TT_DEC_L1_SCRATCH_ADDR + 0x1000u, TT_DEC_L1_ROUND_STAGE_ADDR + ch * sizeof(DecWorkerTop),
                             sizeof(DecWorkerTop), ch, r_top);
        }
    } else {
        round_contribute(TT_DEC_L1_SCRATCH_ADDR + 0x1000u, TT_DEC_L1_ROUND_STAGE_ADDR + h * sizeof(DecWorkerTop),
                         sizeof(DecWorkerTop), h, r_top);
    }
    wait_round(r_top);
}

} // namespace q38dec
