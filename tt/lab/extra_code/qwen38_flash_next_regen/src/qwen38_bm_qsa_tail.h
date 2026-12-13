// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Per-user QSA tail update, BFP8/BFP4 block packing, idx_k 16-blk strip write, MTP checkpointing,
// multi-token FPU idx_k scoring helper, and 6-way SFPU softmax merge for `brisc_qwen38_batch_mtp.cpp`.
#pragma once

#include "qwen38_bm_qsa_idx.h"

namespace q38bm {

// Hardware Tensix PACR BFP8 pack of 4 tokens x 256 dims (1024 FP32 -> 1088 B = [64 exp][1024 sign-mag]) in ~0.2 us!
[[gnu::noinline, gnu::optimize("Os")]] static void bm_pack_kv4_bfp8_half_fast(const float *tok4_x_256,
                                                                              uint8_t *out_1088) {
    sfpu_setup_f32(false);
    sfpu_unpack_f32(uint32_t(uintptr_t(tok4_x_256)), 16u, 0u);
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
    // cfg(70u): In=FP32 (0), Out=BFP8 (6), enable=1 -> 0x061; cfg(68u): 4*16 = 64 B exponent header!
    cfg(70u, 0x00000061u);
    cfg(68u, 4u << 16);
    set_base_cfg(L1Base::Pack, uint32_t(uintptr_t(out_1088)));
    (void)PHYS_RD32(TENSIX_CFG_BASE + 68u * 4u);
    TTI_SETADC(4u, 0u, 1u, 0u);
    for (uint32_t i = 0u; i < 15u; ++i) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    wait_tensix(WAIT_PACK);
    cfg(68u, 0u);
    cfg(70u, 0x00000001u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 68u * 4u);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

struct BmQsaDefTail {
    uint32_t uslot;
    uint32_t n_ik;
    uint32_t ik_blk[2];
    float ik_pooled[2][TT_Q38_IDX_HEAD_DIM];
};

// Hardware SFPU 4-way pool (optional if s1_l1 != 0) + 128-dim RMSNorm (1+w) + BF16 round + 32-pair RoPE!
// Cuts 128K r_tail_done from 36.36 us (1344 soft-float ops on RV32IM) -> ~5 us (-0.37 ms/round!).
[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_write_idx_k_blk(const BmLayerDesc &ld, const BmGlobalDesc &gd, uint32_t uslot,
                                                     uint32_t blk, uint32_t s0_l1, uint32_t s1_l1, uint32_t s2_l1,
                                                     uint32_t s3_l1, uint32_t ikn_w_addr, uint32_t tmp_l1) {
    const uint32_t bch = blk & 7u;
    const uint32_t r0_l1 = tmp_l1 + sizeof(BmQsaTail) + 0x1100u;
    const uint32_t lb = blk >> 3, g = lb >> 4, row = lb & 15u;
    const uint32_t gbase = ld.idx_k_addr + uslot * ld.aux_slot_stride + g * 4096u;
    const uint32_t ik_f32 = r0_l1 + 256u;     // 512 B (128 FP32)
    const uint32_t strip_l1 = ik_f32 + 512u;  // 4096 B (ends at tmp_l1 + 0x4C00 == BmQsaDefTail!)
    noc_read_async(g_cfg.dram_coord[0], gd.rope_addr + (blk * 4u) * 256u, r0_l1, 256u, 0u);
    if (row != 0u)
        noc_read_async(g_cfg.dram_coord[bch], gbase, strip_l1, 4096u, 0u);

    sfpu_setup_f32(false);
    sfpu_unpack_f32(s0_l1, 2u, 0u);
    if (s1_l1 != 0u) {
        sfpu_unpack_f32_pipelined(s1_l1, 2u, 8u, true);
        sfpu_unpack_f32_pipelined(s2_l1, 2u, 16u, true);
        sfpu_unpack_f32_pipelined(s3_l1, 2u, 24u, true);
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);
    for (uint32_t b = 0u; b < 2u; ++b) {
        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
            const uint32_t r = b * 4u + eo;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r));
            if (s1_l1 != 0u) {
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 8u + r));
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 16u + r));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 24u + r));
                TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFPMULI(0x3E80u, 0u, 0u); // * 0.25f
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r));
            }
            if (eo == 0u)
                TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
            else
                TTI_SFPMAD(0u, 0u, 7u, 7u, 0u);
        }
    }
    sfpu_unpack_bf16_to_dst(ikn_w_addr, 128u, 32u);
    const float sq = sfpu_reduce_l67_scalar(ik_f32, 64u);
    const float ir = q38_rsqrtf(sq * (1.0f / 128.0f) + kRmsEps);
    sfpu_load_f32_imm<5u>(ir);
    for (uint32_t b = 0u; b < 2u; ++b) {
        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
            const uint32_t r = b * 4u + eo;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 32u + r));
            TTI_SFPADD(10u, 1u, 10u, 1u, 0u);
            TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r));
        }
    }
    sfpu_pack_blocks(0u, 2u, ik_f32);
    TTI_SETADC(1u, 0u, 2u, 0u);
    noc_wait_id(NOC0_BASE, 0u);
    FENCE();

    auto *vp = (float *)ik_f32;
    const auto *rc = (const float *)r0_l1;
    uint16_t ik_pkg[128];
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float x0 = vp[i], x1 = vp[32u + i];
        const float c = rc[i], s = rc[32u + i];
        ik_pkg[i] = q38_f32_to_bf16(x0 * c - x1 * s);
        ik_pkg[32u + i] = q38_f32_to_bf16(x1 * c + x0 * s);
    }
    for (uint32_t d = 64u; d < 128u; ++d)
        ik_pkg[d] = q38_f32_to_bf16(vp[d]);
    if (row == 0u) {
        auto *sp32 = (uint32_t *)strip_l1;
        for (uint32_t w = 0u; w < 1024u; ++w)
            sp32[w] = 0u;
    }
    auto *tiles16 = (uint16_t *)strip_l1;
    for (uint32_t kt = 0u; kt < 8u; ++kt) {
        uint16_t *tile = tiles16 + kt * 256u;
        for (uint32_t i = 0u; i < 16u; ++i)
            tile[i * 16u + row] = ik_pkg[kt * 16u + i];
    }
    FENCE_L1();
    noc_write_async(g_cfg.dram_coord[bch], gbase, strip_l1, 4096u, 1u);
    noc_wait_id(NOC0_BASE, 1u);
}

// Phase 2 (runs AFTER round_release(r_pkt) overlapped 100% with r_heads attention!):
// finishes deferred idx_k 4 KB RMW strips + drains async aux_ckpt / dram_tail writes (ID 9)!
[[gnu::noinline, gnu::optimize("Os")]] static void
bm_qsa_finish_tail_deferred(const BmLayerDesc &ld, const BmGlobalDesc &gd, uint32_t ikn_w_addr, uint32_t tmp_l1) {
    auto *def = (BmQsaDefTail *)(tmp_l1 + 0x4C00u);
    for (uint32_t k = 0u; k < def->n_ik; ++k) {
        bm_qsa_write_idx_k_blk(ld, gd, def->uslot, def->ik_blk[k], uint32_t(uintptr_t(def->ik_pooled[k])), 0u, 0u, 0u,
                               ikn_w_addr, tmp_l1);
    }
    noc_wait_id(NOC0_BASE, 9u);
    FENCE();
}

// Early idx_k block commit ONLY for B==1 any_idx (128K): direct L1 pointers -> hardware SFPU pool+norm!
[[gnu::noinline, gnu::optimize("Os")]] static void
bm_qsa_write_idx_k_early(const BmLayerDesc &ld, const BmGlobalDesc &gd, uint32_t uslot, uint32_t pos0, uint32_t R_u,
                         uint32_t kv_new_base, uint32_t ikn_w_addr, uint32_t tmp_l1) {
    if (((pos0 & 3u) + R_u) < 4u)
        return;
    const auto *tail = (const BmQsaTail *)tmp_l1;
    const uint32_t pre = pos0 & 3u;
    uint32_t srcs[4];
    for (uint32_t sl = 0u; sl < pre; ++sl)
        srcs[sl] = uint32_t(uintptr_t(tail->idx_k[sl]));
    for (uint32_t t = 0u; t < R_u; ++t) {
        const uint32_t p = pos0 + t, sl = p & 3u;
        srcs[sl] = kv_new_base + t * 2560u + 2048u;
        if (sl == 3u) {
            bm_qsa_write_idx_k_blk(ld, gd, uslot, p >> 2, srcs[0], srcs[1], srcs[2], srcs[3], ikn_w_addr, tmp_l1);
        }
    }
}

// Update ONE user `u`'s QsaTail across R_u consecutive tokens, pack any completed 4-token blocks (slot==3)
// to DRAM KV (+ idx_k immediately if !defer_io && !skip_ik_write), save MTP checkpoints if `save_ckpt`!
[[gnu::noinline, gnu::optimize("Os")]] static void
bm_qsa_update_user_tail(const BmLayerDesc &ld, const BmGlobalDesc &gd, uint32_t uslot, uint32_t pos0, uint32_t R_u,
                        bool use_bfp4, bool save_ckpt, uint32_t kv_new_base, uint32_t ikn_w_addr, uint32_t tmp_l1,
                        uint32_t tail_kv_out, BmQsaUserMeta &meta_out, bool tail_prefetched = false,
                        bool defer_io = false, int32_t draft_ckpt_slot = -1, bool skip_ik_write = false) {
    const uint32_t blk_bytes = use_bfp4 ? TT_Q38_KV_BFP4_BLK_BYTES : TT_Q38_KV_BFP8_BLK_BYTES;
    const uint32_t half_bytes = use_bfp4 ? TT_Q38_KV_BFP4_HALF_BYTES : TT_Q38_KV_BFP8_HALF_BYTES;
    const uint32_t tail_l1 = tmp_l1; // 10240 B
    auto *tail = (BmQsaTail *)tail_l1;
    const uint32_t tail_ch = uslot & 7u, tail_slot = uslot >> 3;
    const uint32_t dram_tail_addr = ld.aux_state_addr + tail_slot * sizeof(BmQsaTail);
    if (tail_prefetched) {
        noc_wait_id(NOC0_BASE, 10u);
        FENCE();
    } else {
        noc_read_sync(g_cfg.dram_coord[tail_ch], dram_tail_addr, tail_l1, sizeof(BmQsaTail));
    }

    const uint32_t pre_tail = pos0 & 3u;
    const uint32_t end_blk = (pos0 + R_u) >> 2;
    const bool need_idx = (end_blk > TT_Q38_IDX_TOP_BLOCKS);
    const bool defer_ckpt = defer_io;
    const bool defer_ik = defer_io && !need_idx;
    auto *def = (BmQsaDefTail *)(tmp_l1 + 0x4C00u);
    if (defer_ckpt) {
        def->uslot = uslot;
        def->n_ik = 0u;
    }

    if (pre_tail > 0u) {
        noc_write_async(g_my_noc0, tail_kv_out, tail_l1, pre_tail * 1024u, ID_SYNC);
        noc_write_async(g_my_noc0, tail_kv_out + 8192u, tail_l1 + 4096u, pre_tail * 1024u, ID_SYNC);
    }

    bool ckpt_infl = false;
    bool kv_infl = false;
    for (uint32_t t = 0u; t < R_u; ++t) {
        const uint32_t p = pos0 + t;
        const uint32_t sl = p & 3u;
        const uint32_t blk = p >> 2;
        const uint32_t nk = kv_new_base + t * 2560u;
        const uint32_t lt_idx = pre_tail + t;
        noc_wait_id(NOC0_BASE, ID_SYNC);
        if (ckpt_infl) {
            noc_wait_wr_sent(NOC0_BASE, 9u);
            ckpt_infl = false;
        }
        noc_write_async(g_my_noc0, tail_l1 + sl * 1024u, nk, 1024u, ID_SYNC);
        noc_write_async(g_my_noc0, tail_l1 + 4096u + sl * 1024u, nk + 1024u, 1024u, ID_SYNC);
        noc_write_async(g_my_noc0, tail_l1 + 8192u + sl * 512u, nk + 2048u, 512u, ID_SYNC);
        noc_write_async(g_my_noc0, tail_kv_out + lt_idx * 1024u, nk, 1024u, ID_SYNC);
        noc_write_async(g_my_noc0, tail_kv_out + 8192u + lt_idx * 1024u, nk + 1024u, 1024u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        FENCE();

        if (save_ckpt && ld.aux_ckpt_addr != 0u && t + 1u < R_u && t < 4u) {
            noc_write_async(g_cfg.dram_coord[tail_ch], ld.aux_ckpt_addr + (tail_slot * 4u + t) * sizeof(BmQsaTail),
                            tail_l1, sizeof(BmQsaTail), 9u);
            ckpt_infl = true;
        }

        if (sl == 3u) {
            const uint32_t bch = blk & 7u;
            const uint32_t kv_l1 = tmp_l1 + sizeof(BmQsaTail) + 0x100u;
            auto *kv_pkg = (uint8_t *)kv_l1;
            if (kv_infl) {
                noc_wait_wr_sent(NOC0_BASE, 1u);
            }
            if (use_bfp4) {
                q38_pack_kv4_bfp4_half(&tail->k[0][0], kv_pkg);
                q38_pack_kv4_bfp4_half(&tail->v[0][0], kv_pkg + half_bytes);
            } else {
                bm_pack_kv4_bfp8_half_fast(&tail->k[0][0], kv_pkg);
                bm_pack_kv4_bfp8_half_fast(&tail->v[0][0], kv_pkg + half_bytes);
            }
            FENCE_L1();
            noc_write_async(g_cfg.dram_coord[bch],
                            ld.state_addr + uslot * ld.state_slot_stride + (blk >> 3) * blk_bytes, kv_l1, blk_bytes,
                            1u);
            kv_infl = true;

            if (!skip_ik_write) {
                if (defer_ik && def->n_ik < 2u) {
                    float *dst_p = def->ik_pooled[def->n_ik];
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        dst_p[d] =
                            0.25f * (tail->idx_k[0][d] + tail->idx_k[1][d] + tail->idx_k[2][d] + tail->idx_k[3][d]);
                    }
                    def->ik_blk[def->n_ik++] = blk;
                } else {
                    bm_qsa_write_idx_k_blk(ld, gd, uslot, blk, uint32_t(uintptr_t(tail->idx_k[0])),
                                           uint32_t(uintptr_t(tail->idx_k[1])), uint32_t(uintptr_t(tail->idx_k[2])),
                                           uint32_t(uintptr_t(tail->idx_k[3])), ikn_w_addr, tmp_l1);
                }
            }
        }

        const uint32_t tlen = (p + 1u) & 3u;
        meta_out.tail_len[t] = tlen;
        meta_out.tail_start[t] = (tlen > 0u) ? (pre_tail + t + 1u - tlen) : 0u;
    }
    noc_wait_id(NOC0_BASE, ID_SYNC);
    if (kv_infl) {
        noc_wait_id(NOC0_BASE, 1u);
    }
    noc_write_async(g_cfg.dram_coord[tail_ch], dram_tail_addr, tail_l1, sizeof(BmQsaTail), 9u);
    if (draft_ckpt_slot >= 0 && ld.aux_ckpt_addr != 0u) {
        noc_write_async(g_cfg.dram_coord[tail_ch],
                        ld.aux_ckpt_addr + (tail_slot * 4u + uint32_t(draft_ckpt_slot)) * sizeof(BmQsaTail), tail_l1,
                        sizeof(BmQsaTail), 9u);
    }
    if (!defer_ckpt) {
        noc_wait_id(NOC0_BASE, 9u);
    }
    meta_out.total_tail_toks = pre_tail + R_u;
    for (uint32_t c = 0u; c < 8u; ++c)
        meta_out.ch_cnt[c] = 0u;
    if (!need_idx) {
        meta_out.union_cnt = end_blk;
        for (uint32_t b = 0u; b < end_blk; ++b) {
            uint32_t m = 0u;
            for (uint32_t t = 0u; t < R_u; ++t) {
                if (b < ((pos0 + t + 1u) >> 2))
                    m |= (1u << t);
            }
            meta_out.entries[b] = b | (m << 16);
        }
    } else {
        meta_out.union_cnt = 0u;
    }
    FENCE_L1();
}

// Hot -O2 inner reduction + fused 32-bin Pass-0 histogram for 16 scored idx_k blocks x <=2 tokens!
// Unrolled 2x (ev/od pair -> 0 branch) + hoisted all_in + branchless exponent bin clamping!
[[gnu::noinline, gnu::optimize("O2")]] static void bm_qsa_idx_reduce_buf(uint32_t buf_addr, uint32_t p, uint32_t R_u, uint32_t base_sc,
                                                    uint32_t cnt, uint32_t blk_base, uint32_t ci_v, const uint32_t *nc,
                                                    uint32_t *my_keys_base, uint32_t key_str, BmIdxPass0 &p0) {
    const auto *yu = (const uint32_t *)buf_addr;
    for (uint32_t sub_t = 0u; sub_t < 2u && (p * 2u + sub_t) < R_u; ++sub_t) {
        const uint32_t tok = p * 2u + sub_t;
        uint32_t *kd = my_keys_base + tok * key_str + base_sc;
        const uint32_t *ev = yu + (sub_t * 2u + 0u) * 16u;
        const uint32_t *od = yu + (sub_t * 2u + 1u) * 16u;
        auto *hb = (uint16_t *)p0.hw[tok];
        uint32_t mn = p0.loc_min[tok], mx = p0.loc_max[tok];
        const uint32_t nc_t = nc[tok];
        const bool all_in = ((blk_base + cnt - 1u) * 8u + ci_v < nc_t);
        auto push_key = [&](uint32_t k, uint32_t j, bool do_hist) {
            const uint32_t q = k >> 22;
            uint32_t bin;
            if (__builtin_expect(q - (123u << 1) < 28u, 1)) {
                bin = 2u + (q - (123u << 1));
            } else {
                if (k >= 0x7F800000u)
                    k = 0u;
                bin = (k == 0u) ? 0u : ((q < (123u << 1)) ? 1u : ((q < (150u << 1)) ? 30u : 31u));
            }
            kd[j] = k;
            if (do_hist) {
                if (k < mn) mn = k;
                if (k > mx) mx = k;
                ++hb[bin];
            }
        };
        if (all_in && cnt == 16u) {
            for (uint32_t j = 0u; j < 16u; j += 4u) {
                const uint32_t ks[4] = {ev[j], od[j], ev[j + 2u], od[j + 2u]};
                for (uint32_t m = 0u; m < 4u; ++m)
                    push_key(ks[m], j + m, true);
            }
        } else {
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint32_t key = (j & 1u) ? od[j & ~1u] : ev[j];
                push_key(key, j, all_in || ((blk_base + j) * 8u + ci_v < nc_t));
            }
        }
        p0.loc_min[tok] = mn;
        p0.loc_max[tok] = mx;
    }
}

// Helper: score ALL blocks `0..max_complete-1` of user `u` for ALL `R_u` tokens in ONE SINGLE DRAM read of `idx_k`!
// Unified across BOTH B==1 (lh=h, u_nh=nh -> exact ch=h&7!) AND par_u_qsa (lh=0..u_nh-1 -> 8-ch striped, sorted for u_nh>=8!).
[[gnu::noinline, gnu::optimize("O2")]] static uint32_t bm_qsa_score_idx_user(uint32_t idx_base, uint32_t idx_q_user_l1, uint32_t pos0,
                                                        uint32_t R_u, uint32_t max_complete, uint32_t *my_keys_base,
                                                        uint32_t key_str, uint16_t *my_blks, BmIdxPass0 &p0,
                                                        uint32_t lh = 0xFFFFFFFFu, uint32_t u_nh = 0u) {
    if (u_nh == 0u) {
        lh = g_cfg.helper_idx;
        u_nh = g_cfg.num_helpers;
    }
    uint32_t nc[TT_BM_MAX_MTP_K + 1u]{};
    for (uint32_t t = 0u; t < R_u; ++t) {
        nc[t] = (pos0 + t + 1u) >> 2;
        p0.loc_min[t] = 0xFFFFFFFFu;
        p0.loc_max[t] = 0u;
        for (uint32_t w = 0u; w < 16u; ++w)
            p0.hw[t][w] = 0u;
    }

    // idx_q_user_l1 is ALREADY pre-tiled [n_pass][8 K-tiles][8][16] BF16 by r_prep (0 us local pack!).
    const uint32_t n_pass = (R_u + 1u) >> 1;
    bm_qsa_idx_setup(idx_q_user_l1);
    const uint32_t max_ch_blks = (max_complete + 7u) >> 3;
    const uint32_t total_g = (max_ch_blks + 15u) >> 4;
    const uint32_t total_s = total_g * 8u;
    const uint32_t n_st = (total_s > lh) ? ((total_s - 1u - lh) / u_nh + 1u) : 0u;
    constexpr uint32_t kSb = 4096u;
    // Keep bulk DRAM idx_k reads strictly on NOC0 (Blackhole NoC1 bulk-read + write deadlock hazard!).
    constexpr uint32_t rd_noc = NOC0_BASE;
    for (uint32_t i = 0u; i < 6u && i < n_st; ++i) {
        const uint32_t s = lh + i * u_nh;
        noc_read_async_on(rd_noc, g_cfg.dram_coord[s & 7u], idx_base + (s >> 3) * kSb,
                          TT_BM_L1_W_STAGE_ADDR + i * kSb, kSb, i);
    }

    uint32_t n_sc = 0u;
    bool has_pend = false;
    uint32_t pend_buf = 0u, pend_p = 0u, pend_sc = 0u, pend_cnt = 0u, pend_lb0 = 0u, pend_ci = 0u, ob_idx = 0u;
    for (uint32_t i = 0u; i < n_st; ++i) {
        const uint32_t s = lh + i * u_nh;
        const uint32_t ci = s & 7u, g = s >> 3, lb0 = g << 4;
        const uint32_t ch_b = (max_complete > ci) ? ((max_complete - 1u - ci) / 8u + 1u) : 0u;
        uint32_t cnt = (lb0 < ch_b) ? ((ch_b - lb0 < 16u) ? (ch_b - lb0) : 16u) : 0u;
        noc_wait_id(rd_noc, i & 7u);
        if (i + 6u < n_st) {
            const uint32_t ns = lh + (i + 6u) * u_nh;
            noc_read_async_on(rd_noc, g_cfg.dram_coord[ns & 7u], idx_base + (ns >> 3) * kSb,
                              TT_BM_L1_W_STAGE_ADDR + ((i + 6u) & 7u) * kSb, kSb, (i + 6u) & 7u);
        }
        if (cnt == 0u || n_sc >= key_str)
            continue;
        if (n_sc + cnt > key_str)
            cnt = key_str - n_sc;
        const uint32_t stage = TT_BM_L1_W_STAGE_ADDR + (i & 7u) * kSb;
        for (uint32_t p = 0u; p < n_pass; ++p) {
            if (has_pend) {
                wait_tensix(WAIT_PACK);
                FENCE();
            }
            const uint32_t cur_buf = TT_BM_L1_SCRATCH_ADDR + (ob_idx & 1u) * 512u;
            bm_qsa_idx_launch_16blks(stage, idx_q_user_l1 + p * 2048u, cur_buf, p == 0u);
            if (p == 0u) {
                uint32_t b = (lb0 << 3) + ci;
                for (uint32_t j = 0u; j < cnt; ++j, b += 8u)
                    my_blks[n_sc + j] = uint16_t(b);
            }
            if (has_pend) {
                bm_qsa_idx_reduce_buf(pend_buf, pend_p, R_u, pend_sc, pend_cnt, pend_lb0, pend_ci, nc, my_keys_base,
                                      key_str, p0);
            }
            pend_buf = cur_buf;
            pend_p = p;
            pend_sc = n_sc;
            pend_cnt = cnt;
            pend_lb0 = lb0;
            pend_ci = ci;
            has_pend = true;
            ++ob_idx;
        }
        n_sc += cnt;
    }
    if (has_pend) {
        wait_tensix(WAIT_PACK);
        FENCE();
        bm_qsa_idx_reduce_buf(pend_buf, pend_p, R_u, pend_sc, pend_cnt, pend_lb0, pend_ci, nc, my_keys_base, key_str,
                              p0);
    }
    for (uint32_t id = 0u; id < 8u; ++id)
        noc_wait_id(rd_noc, id);
    return n_sc;
}

// Reusable 6-way batched SFPU softmax merge into Dst[0..15]!
[[gnu::noinline, gnu::optimize("Os")]] static float bm_qsa_sfpu_merge_slots(const uint32_t *o_addrs, const float *ms, const float *ls,
                                                       uint32_t n_act, float m_max, uint32_t exp_l1) {
    sfpu_setup_f32(false);
    float lh = 0.0f;
    float ws[TT_BM_MAX_HELPERS];
    auto *eb = (float *)exp_l1;
    for (uint32_t b0 = 0u; b0 < n_act; b0 += 32u) {
        const uint32_t cnt = (n_act - b0 < 32u) ? (n_act - b0) : 32u;
        for (uint32_t i = 0u; i < cnt; ++i)
            eb[(i >> 3) * 16u + (i & 7u) * 2u] = ms[b0 + i] - m_max;
        FENCE_L1();
        sfpu_unpack_f32(exp_l1, 1u, 0u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        sfpu_exp_neg_lreg0();
        TTI_SFPSTORE(0u, 3u, 0u, 0u);
        sfpu_pack_blocks(0u, 1u, exp_l1);
        FENCE();
        for (uint32_t i = 0u; i < cnt; ++i) {
            const float w = eb[(i >> 3) * 16u + (i & 7u) * 2u];
            ws[b0 + i] = w;
            lh += ls[b0 + i] * w;
        }
    }
    for (uint32_t k0 = 0u; k0 < n_act; k0 += 6u) {
        const uint32_t bc = (n_act - k0 < 6u) ? (n_act - k0) : 6u;
        if (k0 > 0u) {
            TTI_STALLWAIT(STALL_UNPACK, WAIT_SFPU);
        }
        for (uint32_t j = 0u; j < bc; ++j) {
            sfpu_unpack_f32_pipelined(o_addrs[k0 + j], 4u, 16u + j * 16u, true);
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        for (uint32_t j = 0u; j < bc; ++j) {
            const uint32_t bits = q38_f32_to_u32(ws[k0 + j]);
            tensix_instruction(TT_OP_SFPLOADI(2u + j, 8u, bits >> 16));
            tensix_instruction(TT_OP_SFPLOADI(2u + j, 10u, bits & 0xFFFFu));
        }
        for (uint32_t b = 0u; b < 4u; ++b) {
            for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                const uint32_t r = b * 4u + eo;
                if (k0 == 0u) {
                    TTI_SFPLOADI(0u, 0u, 0u);
                } else {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r));
                }
                for (uint32_t j = 0u; j < bc; ++j) {
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 16u + j * 16u + r));
                    tensix_instruction(TT_OP_SFPMAD(1u, 2u + j, 0u, 0u, 0u));
                }
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r));
            }
        }
        wait_tensix(WAIT_SFPU);
    }
    return lh;
}

} // namespace q38bm
