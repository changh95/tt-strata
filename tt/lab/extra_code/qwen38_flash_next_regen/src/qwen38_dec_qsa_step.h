// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full B=1 QSA step (`run_qsa_step`): proj(264) -> 11-helper norm+RoPE -> tail/KV update ->
// FPU 16-blk indexer (pos>2048) -> direct BFP8 UNPACR 6-head SFPU attn -> 6-head merge -> o_proj!
#pragma once

#include "qwen38_dec_qsa.h"

namespace q38dec {

static inline uint32_t qsa_l1_tail_addr(uint32_t sub_idx) {
    return TT_DEC_L1_EXTRA_ADDR + 0x10000u + sub_idx * sizeof(DecQsaTail); // 12 x 10240 B = 122880 B <= 0x138000!
}

static inline void qsa_reset_l1_tails() {
    if (g_cfg.core_idx == 0u && g_cfg.num_leads >= 4u) {
        auto *p = (uint32_t *)qsa_l1_tail_addr(0u);
        for (uint32_t i = 0u; i < 12u * (sizeof(DecQsaTail) / 4u); ++i) {
            p[i] = 0u;
        }
    }
}

[[gnu::noinline]] static void dec_qsa_root_update_tail(const DecLayerDesc &ld, const DecGlobalDesc &gd, uint32_t pos,
                                                       bool use_bfp4, uint32_t num_complete, uint32_t tail_cnt,
                                                       bool use_l1_tail) {
    const uint32_t slot = pos & 3u;
    const uint32_t blk_bytes = use_bfp4 ? TT_Q38_KV_BFP4_BLK_BYTES : TT_Q38_KV_BFP8_BLK_BYTES;
    const uint32_t half_bytes = use_bfp4 ? TT_Q38_KV_BFP4_HALF_BYTES : TT_Q38_KV_BFP8_HALF_BYTES;
    const bool async_slot3 = (slot == 3u && use_l1_tail && g_cfg.num_helpers >= 112u && !use_bfp4);
    const uint32_t tail_l1 = use_l1_tail ? qsa_l1_tail_addr(ld.sub_idx) : TT_DEC_L1_SCRATCH_ADDR;
    auto *tail = (DecQsaTail *)tail_l1;
    const uint32_t new_kv_l1 = TT_DEC_L1_SCRATCH_ADDR + sizeof(DecQsaTail);
    // Hardware NoC self-DMA copies K(1024B), V(1024B), idx_k(512B) into tail in ~0.06 us (vs 4.7 us scalar)!
    noc_write_async(g_my_noc0, tail_l1 + slot * 1024u, new_kv_l1, 1024u, ID_SYNC);
    noc_write_async(g_my_noc0, tail_l1 + 4096u + slot * 1024u, new_kv_l1 + 1024u, 1024u, ID_SYNC);
    noc_write_async(g_my_noc0, tail_l1 + 8192u + slot * 512u, new_kv_l1 + 2048u, 512u, ID_SYNC);
    if (!use_l1_tail) {
        noc_wait_id(NOC0_BASE, ID_SYNC);
        noc_write_async(g_cfg.dram_coord[0], ld.aux_state_addr + slot * 1024u, tail_l1 + slot * 1024u, 1024u, ID_SYNC);
        noc_write_async(g_cfg.dram_coord[0], ld.aux_state_addr + 4096u + slot * 1024u, tail_l1 + 4096u + slot * 1024u,
                        1024u, ID_SYNC);
        noc_write_async(g_cfg.dram_coord[0], ld.aux_state_addr + 8192u + slot * 512u, tail_l1 + 8192u + slot * 512u,
                        512u, ID_SYNC);
    }
    noc_wait_id(NOC0_BASE, ID_SYNC);
    FENCE();

    if (slot == 3u && async_slot3) {
        // Offload slot==3 BFP8 KV + idx_k pack to helpers 103..111 during attention (0 us on critical path!).
        // Send BOTH tail->idx_k[4][128] (2048 B) AND ikn_w (256 B) to Helper 103's private EXTRA_ADDR so
        // r_heads multicast over SUB_BUF[0..0x3000) can never clobber ikn_w!
        noc_write_async(g_cfg.helper_coords[103u], TT_DEC_L1_EXTRA_ADDR + 0xA000u, tail_l1 + 8192u, 2048u, ID_SYNC);
        noc_write_async(g_cfg.helper_coords[103u], TT_DEC_L1_EXTRA_ADDR + 0xA800u,
                        TT_DEC_L1_SUB_BUF_ADDR + 0x2200u + 1280u, 256u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
    } else if (slot == 3u) {
        const uint32_t blk = pos >> 2;
        const uint32_t bch = blk & 7u;
        const uint32_t kv_l1 = TT_DEC_L1_SCRATCH_ADDR + sizeof(DecQsaTail) + 0x1000u;
        auto *kv_pkg = (uint8_t *)kv_l1;
        if (use_bfp4) {
            q38_pack_kv4_bfp4_half(&tail->k[0][0], kv_pkg);
            q38_pack_kv4_bfp4_half(&tail->v[0][0], kv_pkg + half_bytes);
        } else {
            q38_pack_kv4_bfp8_half(&tail->k[0][0], kv_pkg);
            q38_pack_kv4_bfp8_half(&tail->v[0][0], kv_pkg + half_bytes);
        }
        noc_write_sync(g_cfg.dram_coord[bch], ld.state_addr + (blk >> 3) * blk_bytes, kv_l1, blk_bytes);

        float pooled[TT_Q38_IDX_HEAD_DIM];
        for (uint32_t d = 0u; d < 128u; ++d) {
            pooled[d] = 0.25f * (tail->idx_k[0][d] + tail->idx_k[1][d] + tail->idx_k[2][d] + tail->idx_k[3][d]);
        }
        const uint32_t r0_l1 = kv_l1 + 0x1000u;
        noc_read_sync(g_cfg.dram_coord[0], gd.rope_addr + (blk * 4u) * 256u, r0_l1, 256u);
        const auto *ikn_w = (const uint16_t *)(TT_DEC_L1_SUB_BUF_ADDR + 0x2200u + 1280u);
        dec_qsa_norm_rope(pooled, ikn_w, 128u, (const float *)r0_l1);
        const uint32_t ik_l1 = r0_l1 + 256u;
        auto *ik_pkg = (uint16_t *)ik_l1;
        for (uint32_t d = 0u; d < 128u; ++d) {
            ik_pkg[d] = q38_f32_to_bf16(pooled[d]);
        }
        // Write 16-block transposed BF16 strip (`pack_bf16_tensix_rows`: tile[i*16 + row]), matching Track 2 & Track 3!
        const uint32_t lb = blk >> 3;
        const uint32_t g = lb >> 4;
        const uint32_t row = lb & 15u;
        const uint32_t gbase = ld.idx_k_addr + g * 4096u;
        const uint32_t strip_l1 = ik_l1 + 256u;
        if (row == 0u) {
            auto *sp32 = (uint32_t *)strip_l1;
            for (uint32_t w = 0u; w < 1024u; ++w) sp32[w] = 0u;
        } else {
            noc_read_sync(g_cfg.dram_coord[bch], gbase, strip_l1, 4096u);
        }
        auto *tiles16 = (uint16_t *)strip_l1;
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
            uint16_t *tile = tiles16 + kt * 256u;
            for (uint32_t i = 0u; i < 16u; ++i)
                tile[i * 16u + row] = ik_pkg[kt * 16u + i];
        }
        FENCE_L1();
        noc_write_sync(g_cfg.dram_coord[bch], gbase, strip_l1, 4096u);
    }

    auto *pkt = (DecQsaPkt *)TT_DEC_L1_QSA_PKT_ADDR;
    const uint32_t eff_tail = async_slot3 ? 4u : tail_cnt;
    const uint32_t eff_complete = async_slot3 ? (pos >> 2) : num_complete;
    pkt->tail_count = eff_tail;
    pkt->use_bfp4 = use_bfp4 ? 1u : 0u;
    pkt->async_pack_blk = async_slot3 ? (pos >> 2) : 0xFFFFFFFFu;
    if (eff_tail > 0u) {
        noc_write_async(g_my_noc0, TT_DEC_L1_QSA_PKT_ADDR + uint32_t(offsetof(DecQsaPkt, tail_k)), tail_l1,
                        eff_tail * 1024u, ID_SYNC);
        noc_write_async(g_my_noc0, TT_DEC_L1_QSA_PKT_ADDR + uint32_t(offsetof(DecQsaPkt, tail_v)), tail_l1 + 4096u,
                        eff_tail * 1024u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        FENCE();
    }
    if (eff_complete <= TT_Q38_IDX_TOP_BLOCKS) {
        pkt->selected_count = eff_complete;
        for (uint32_t b = 0u; b < eff_complete; ++b) {
            pkt->selected_blocks[b] = uint16_t(b);
        }
    }
}

// Pack 1 token (256 floats = 16 sections) of BFP8 into [16 B exps] + [256 B data] for 8-way parallel slot==3 KV pack!
static inline void qsa_pack_1tok_bfp8(const float *tok256, uint8_t *exp16, uint8_t *dat256) {
    for (uint32_t sec = 0u; sec < 16u; ++sec) {
        const float *src = tok256 + sec * 16u;
        uint32_t max_exp = 0u;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t e = (q38_f32_to_u32(src[i]) >> 23) & 0xFFu;
            if (e > max_exp && e < 255u) {
                max_exp = e;
            }
        }
        exp16[sec] = uint8_t(max_exp);
        uint8_t *dst = dat256 + sec * 16u;
        if (max_exp == 0u) {
            for (uint32_t i = 0u; i < 16u; ++i) {
                dst[i] = 0u;
            }
            continue;
        }
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t bits = q38_f32_to_u32(src[i]);
            const uint32_t e = (bits >> 23) & 0xFFu;
            if (e == 0u) {
                dst[i] = 0u;
                continue;
            }
            const uint32_t shift = max_exp - e;
            if (shift >= 8u) {
                dst[i] = 0u;
                continue;
            }
            const uint32_t mant = 0x800000u | (bits & 0x7FFFFFu);
            const uint32_t rshift = 17u + shift;
            uint32_t mag = (mant + (1u << (rshift - 1u))) >> rshift;
            if (mag > 127u) {
                mag = 127u;
            }
            dst[i] = (mag == 0u) ? 0u : uint8_t(((bits >> 31) << 7) | mag);
        }
    }
}

[[gnu::noinline]] static void dec_qsa_async_pack_slot3(const DecLayerDesc &ld, const DecGlobalDesc &gd,
                                                       uint32_t r_heads, uint32_t r_out, uint32_t blocks) {
    const auto *pkt = (const DecQsaPkt *)TT_DEC_L1_QSA_PKT_ADDR;
    const uint32_t blk = pkt->async_pack_blk;
    if (blk == 0xFFFFFFFFu) {
        return;
    }
    const uint32_t h = g_cfg.helper_idx;
    const uint32_t bch = blk & 7u;
    if (h >= 104u && h <= 111u) {
        // Helpers 104..107 pack K tokens 0..3 -> Helper 104 writes 1088 B K block + signals r_out slot blocks+1;
        // Helpers 108..111 pack V tokens 0..3 -> Helper 108 writes 1088 B V block + signals r_out slot blocks+2!
        const bool is_v = (h >= 108u);
        const uint32_t t = h & 3u;
        const float *src = is_v ? pkt->tail_v[t] : pkt->tail_k[t];
        const uint32_t pkg_base = TT_DEC_L1_EXTRA_ADDR + 0xB000u;
        const uint32_t my_e = TT_DEC_L1_EXTRA_ADDR + 0xB800u;
        const uint32_t my_d = TT_DEC_L1_EXTRA_ADDR + 0xB900u;
        const uint32_t ldr = is_v ? 108u : 104u;
        if (t == 0u) {
            qsa_pack_1tok_bfp8(src, (uint8_t *)(pkg_base + 0u), (uint8_t *)(pkg_base + 64u));
            for (uint32_t ot = 1u; ot < 4u; ++ot) {
                wait_exact(TT_DEC_L1_HANDOFF_ADDR + (112u + ot) * 16u, r_heads);
            }
            const uint32_t dram_a =
                ld.state_addr + (blk >> 3) * TT_Q38_KV_BFP8_BLK_BYTES + (is_v ? TT_Q38_KV_BFP8_HALF_BYTES : 0u);
            noc_write_sync(g_cfg.dram_coord[bch], dram_a, pkg_base, TT_Q38_KV_BFP8_HALF_BYTES);
            round_contribute(0u, 0u, 0u, blocks + (is_v ? 2u : 1u), r_out);
        } else {
            qsa_pack_1tok_bfp8(src, (uint8_t *)my_e, (uint8_t *)my_d);
            noc_write_async(g_cfg.helper_coords[ldr], pkg_base + t * 16u, my_e, 16u, 0u);
            post_sequenced(g_cfg.helper_coords[ldr], pkg_base + 64u + t * 256u, my_d, 256u,
                           TT_DEC_L1_HANDOFF_ADDR + (112u + t) * 16u, r_heads);
        }
    } else if (h == 103u) {
        const auto *ik4 = (const float *)(TT_DEC_L1_EXTRA_ADDR + 0xA000u);
        float pooled[128];
        for (uint32_t d = 0u; d < 128u; ++d) {
            pooled[d] = 0.25f * (ik4[d] + ik4[128u + d] + ik4[256u + d] + ik4[384u + d]);
        }
        const uint32_t r0_l1 = TT_DEC_L1_EXTRA_ADDR + 0xB000u;
        noc_read_sync(g_cfg.dram_coord[0], gd.rope_addr + (blk * 4u) * 256u, r0_l1, 256u);
        // Read private copy of ikn_w (sent to EXTRA_ADDR+0xA800 before r_pkt -> immune to r_heads SUB_BUF mcast!)
        const auto *ikn_w = (const uint16_t *)(TT_DEC_L1_EXTRA_ADDR + 0xA800u);
        dec_qsa_norm_rope(pooled, ikn_w, 128u, (const float *)r0_l1);
        const uint32_t ik_l1 = r0_l1 + 256u;
        auto *ik_pkg = (uint16_t *)ik_l1;
        for (uint32_t d = 0u; d < 128u; ++d) {
            ik_pkg[d] = q38_f32_to_bf16(pooled[d]);
        }
        const uint32_t lb = blk >> 3;
        const uint32_t g = lb >> 4;
        const uint32_t row = lb & 15u;
        const uint32_t gbase = ld.idx_k_addr + g * 4096u;
        const uint32_t strip_l1 = ik_l1 + 256u;
        if (row == 0u) {
            auto *sp32 = (uint32_t *)strip_l1;
            for (uint32_t w = 0u; w < 1024u; ++w) sp32[w] = 0u;
        } else {
            noc_read_sync(g_cfg.dram_coord[bch], gbase, strip_l1, 4096u);
        }
        auto *tiles16 = (uint16_t *)strip_l1;
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
            uint16_t *tile = tiles16 + kt * 256u;
            for (uint32_t i = 0u; i < 16u; ++i)
                tile[i * 16u + row] = ik_pkg[kt * 16u + i];
        }
        FENCE_L1();
        noc_write_sync(g_cfg.dram_coord[bch], gbase, strip_l1, 4096u);
        round_contribute(0u, 0u, 0u, blocks + 0u, r_out);
    }
}

// Reusable 2-phase 6-way batched SFPU merge into Dst[0..15]:
// 1) 32-lane SFPU exp(m - m_max) for all n_act partials, 2) 6-partial/pass Dst[0..15] accumulate!
[[gnu::noinline]] static float dec_qsa_sfpu_merge_slots(const uint8_t *slots, const float *ms, const float *ls,
                                                        uint32_t n_act, float m_max, uint32_t parts_base) {
    sfpu_setup_f32(false);
    float lh = 0.0f;
    float ws[TT_DEC_MAX_HELPERS];
    const uint32_t exp_l1 = TT_DEC_L1_EXTRA_ADDR + 0x8000u;
    auto *eb = (float *)exp_l1;
    for (uint32_t b0 = 0u; b0 < n_act; b0 += 32u) {
        const uint32_t cnt = (n_act - b0 < 32u) ? (n_act - b0) : 32u;
        for (uint32_t i = 0u; i < cnt; ++i) {
            eb[(i >> 3) * 16u + (i & 7u) * 2u] = ms[b0 + i] - m_max;
        }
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
        for (uint32_t j = 0u; j < bc; ++j) {
            const uint32_t o_src =
                parts_base + uint32_t(slots[k0 + j]) * sizeof(DecQsaPart) + uint32_t(offsetof(DecQsaPart, o));
            sfpu_unpack_f32(o_src, 4u, 16u + j * 16u);
            wait_tensix(WAIT_UNPACK0);
        }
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

[[gnu::noinline]] static void dec_qsa_attn_worker(const DecLayerDesc &ld, const DecGlobalDesc &gd, bool use_bfp4,
                                                  uint32_t r_heads, uint32_t r_out, uint32_t blocks, uint32_t out_tasks,
                                                  uint32_t out_half_bytes) {
    const uint32_t h = g_cfg.helper_idx;
    const uint32_t nh = g_cfg.num_helpers;
    const bool by_ch = (nh >= 64u && (nh % 8u) == 0u);
    const uint32_t ch = h & 7u;
    const uint32_t sub = h >> 3;
    const uint32_t sub_cnt = nh >> 3;
    const uint32_t blk_bytes = use_bfp4 ? TT_Q38_KV_BFP4_BLK_BYTES : TT_Q38_KV_BFP8_BLK_BYTES;
    const uint32_t half_bytes = use_bfp4 ? TT_Q38_KV_BFP4_HALF_BYTES : TT_Q38_KV_BFP8_HALF_BYTES;
    const auto *pkt = (const DecQsaPkt *)TT_DEC_L1_QSA_PKT_ADDR;

    // Single-pass pipelined u32 scan of selected_blocks: builds BOTH my_blks AND ch_cnt[8] (eliminates 2nd L1 scan!)
    const uint32_t max_short = (nh >= 112u) ? 103u : nh;
    const uint32_t sel_cnt = pkt->selected_count;
    const bool short_1to1 = (sel_cnt + 1u <= max_short);
    const bool use_tree_merge = (!short_1to1 && by_ch && nh >= 112u);
    uint16_t my_blks[TT_Q38_IDX_TOP_BLOCKS];
    uint32_t n_my = 0u;
    uint32_t ch_cnt[8]{};
    if (short_1to1) {
        if (h < sel_cnt) {
            my_blks[n_my++] = pkt->selected_blocks[h];
        }
    } else if (by_ch) {
        const auto *sb32 = (const uint32_t *)pkt->selected_blocks;
        const uint32_t n_pairs = sel_cnt >> 1;
        auto handle_blk = [&](uint32_t blk) {
            const uint32_t bc = blk & 7u;
            const uint32_t idx = ch_cnt[bc]++;
            if (bc == ch && (idx % sub_cnt) == sub) {
                my_blks[n_my++] = uint16_t(blk);
            }
        };
        for (uint32_t p = 0u; p < n_pairs; p += 2u) {
            const uint32_t w0 = sb32[p];
            if (p + 1u < n_pairs) {
                const uint32_t w1 = sb32[p + 1u];
                handle_blk(w0 & 0xFFFFu);
                handle_blk(w0 >> 16);
                handle_blk(w1 & 0xFFFFu);
                handle_blk(w1 >> 16);
            } else {
                handle_blk(w0 & 0xFFFFu);
                handle_blk(w0 >> 16);
            }
        }
        if (sel_cnt & 1u) {
            handle_blk(pkt->selected_blocks[sel_cnt - 1u]);
        }
    } else {
        for (uint32_t i = h; i < sel_cnt; i += nh) {
            my_blks[n_my++] = pkt->selected_blocks[i];
        }
    }

    const uint32_t tail_owner = short_1to1 ? sel_cnt : (use_tree_merge ? 102u : 0u);
    const bool do_tail = (h == tail_owner && pkt->tail_count > 0u);
    const bool i_have_work = (n_my > 0u || do_tail);
    const uint32_t parts_l1 = TT_DEC_L1_EXTRA_ADDR; // 6 x 1040 B = 6240 B
    auto *parts = (DecQsaPart *)parts_l1;

    // Fire 2 KB KV block reads BEFORE 52 KB o_proj prefetch so KV blocks go to the HEAD of the DRAM FIFO!
    const uint32_t raw_base = TT_DEC_L1_EXTRA_ADDR + 0x2000u;
    if (n_my > 0u) {
        const uint32_t b0 = my_blks[0];
        noc_read_async(g_cfg.dram_coord[b0 & 7u], ld.state_addr + (b0 >> 3) * blk_bytes, raw_base, blk_bytes, 0u);
    }
    bool prefetched_here = false;
    if (h < out_tasks && n_my == 0u && !short_1to1) {
        noc_read_async(g_cfg.dram_coord[h & 7u], ld.out_dram_addr + (h >> 3) * out_half_bytes,
                       TT_DEC_L1_W_PREFETCH_ADDR, out_half_bytes, ID_PREFETCH);
        prefetched_here = true;
    }

    if (i_have_work) {
        sfpu_setup_f32(false);
        sfpu_unpack_f32(TT_DEC_L1_QSA_PKT_ADDR + uint32_t(offsetof(DecQsaPkt, q)), 24u, 0u);
        wait_tensix(WAIT_UNPACK0);
        qsa_record_attn_replays();
        float mh6[6], lh6[6];
        for (uint32_t qh = 0u; qh < 6u; ++qh) {
            mh6[qh] = -1e30f;
            lh6[qh] = 0.0f;
        }
        const uint32_t red_l1 = TT_DEC_L1_EXTRA_ADDR + 0x8000u;
        if (!use_bfp4 && n_my > 0u) {
            qsa_setup_bfp8_unpack(); // Configure BFP8 UNPACK0 ONCE for all n_my blocks (0 cfg writes in loop)!
        }
        for (uint32_t bi = 0u; bi < n_my; ++bi) {
            const uint32_t slot = bi & 1u;
            const uint32_t cur_raw = raw_base + slot * 0x1000u;
            if (bi + 1u < n_my) {
                const uint32_t nb = my_blks[bi + 1u];
                const uint32_t nslot = (bi + 1u) & 1u;
                noc_read_async(g_cfg.dram_coord[nb & 7u], ld.state_addr + (nb >> 3) * blk_bytes,
                               raw_base + nslot * 0x1000u, blk_bytes, nslot);
            }
            noc_wait_id(NOC0_BASE, slot);
            FENCE();
            if (short_1to1 && bi + 1u == n_my && h < out_tasks && !prefetched_here) {
                noc_read_async(g_cfg.dram_coord[h & 7u], ld.out_dram_addr + (h >> 3) * out_half_bytes,
                               TT_DEC_L1_W_PREFETCH_ADDR, out_half_bytes, ID_PREFETCH);
                prefetched_here = true;
            }
            if (use_bfp4) {
                const uint32_t k_f32 = TT_DEC_L1_EXTRA_ADDR + 0x4000u;
                const uint32_t v_f32 = TT_DEC_L1_EXTRA_ADDR + 0x5000u;
                q38_unpack_kv4_bfp4_half((const uint8_t *)cur_raw, (float *)k_f32);
                q38_unpack_kv4_bfp4_half((const uint8_t *)(cur_raw + half_bytes), (float *)v_f32);
                dec_qsa_sfpu_blk_6h(k_f32, v_f32, red_l1, 4u, false, mh6, lh6);
            } else {
                dec_qsa_sfpu_blk_6h(cur_raw, cur_raw + half_bytes, red_l1, 4u, true, mh6, lh6);
            }
        }
        if (do_tail) {
            if (!use_bfp4 && n_my > 0u) {
                sfpu_restore_unpack_f32();
            }
            dec_qsa_sfpu_blk_6h(TT_DEC_L1_QSA_PKT_ADDR + uint32_t(offsetof(DecQsaPkt, tail_k)),
                                TT_DEC_L1_QSA_PKT_ADDR + uint32_t(offsetof(DecQsaPkt, tail_v)), red_l1, pkt->tail_count,
                                false, mh6, lh6);
        }
        qsa_restore_fold_replay();
        // Pack direct-to-slot when dst helper == self (0 scalar memcpy!), send others via Dual-NoC!
        for (uint32_t qh = 0u; qh < 6u; ++qh) {
            const uint32_t dst_h = use_tree_merge ? (54u + qh * 8u + ch) : qh;
            const uint32_t dst_idx = use_tree_merge ? sub : h;
            if (dst_h == h) {
                const uint32_t dst_slot = TT_DEC_L1_SCRATCH_ADDR + dst_idx * sizeof(DecQsaPart);
                auto *dp = (DecQsaPart *)dst_slot;
                dp->m = mh6[qh];
                dp->l = lh6[qh];
                sfpu_pack_blocks(96u + qh * 16u, 4u, dst_slot + uint32_t(offsetof(DecQsaPart, o)));
            } else {
                parts[qh].m = mh6[qh];
                parts[qh].l = lh6[qh];
                sfpu_pack_blocks(96u + qh * 16u, 4u,
                                 parts_l1 + qh * sizeof(DecQsaPart) + uint32_t(offsetof(DecQsaPart, o)));
            }
        }
        TTI_SETADC(1u, 0u, 2u, 0u);
        FENCE_L1();

        for (uint32_t qh = 0u; qh < 6u; ++qh) {
            const uint32_t dst_h = use_tree_merge ? (54u + qh * 8u + ch) : qh;
            if (dst_h == h) {
                continue;
            }
            const uint32_t dst_idx = use_tree_merge ? sub : h;
            const uint32_t dst_slot = TT_DEC_L1_SCRATCH_ADDR + dst_idx * sizeof(DecQsaPart);
            const uint32_t noc = (g_cfg.is_silicon && ((qh ^ h) & 1u)) ? NOC1_BASE : NOC0_BASE;
            post_sequenced_on(noc, g_cfg.helper_coords[dst_h], dst_slot, parts_l1 + qh * sizeof(DecQsaPart),
                              sizeof(DecQsaPart), TT_DEC_L1_HANDOFF_ADDR + dst_idx * 16u, r_heads);
        }
    }
    if (h < out_tasks && !prefetched_here) {
        if (!i_have_work && short_1to1 && g_cfg.is_silicon) {
            const uint32_t wt0 = wall_clock_lo();
            while (uint32_t(wall_clock_lo() - wt0) < 1100u) {
            }
        }
        noc_read_async(g_cfg.dram_coord[h & 7u], ld.out_dram_addr + (h >> 3) * out_half_bytes,
                       TT_DEC_L1_W_PREFETCH_ADDR, out_half_bytes, ID_PREFETCH);
    }

    // Active check directly from ch_cnt[0..7] (ZERO 2nd scan of selected_blocks[512]!)
    const bool is_stage1 = (use_tree_merge && h >= 54u && h < 102u);
    if (is_stage1 || h < 6u) {
        auto wi_active = [&](uint32_t wi) -> bool {
            if (pkt->tail_count > 0u && wi == tail_owner) {
                return true;
            }
            if (short_1to1) {
                return wi < sel_cnt;
            }
            if (by_ch) {
                return (wi >> 3) < ch_cnt[wi & 7u];
            }
            return wi < sel_cnt;
        };
        if (is_stage1) {
            const uint32_t qh = (h - 54u) >> 3;
            const uint32_t g = (h - 54u) & 7u;
            uint8_t slots[16];
            float ms[16], ls[16];
            uint32_t n_act = 0u;
            float m_max = -1e30f;
            for (uint32_t s = 0u; s < sub_cnt; ++s) {
                const uint32_t wi = s * 8u + g;
                if (!wi_active(wi)) {
                    continue;
                }
                if (wi != h) {
                    wait_exact(TT_DEC_L1_HANDOFF_ADDR + s * 16u, r_heads);
                }
                const auto &src = *(const DecQsaPart *)(TT_DEC_L1_SCRATCH_ADDR + s * sizeof(DecQsaPart));
                if (src.l == 0.0f) {
                    continue;
                }
                slots[n_act] = uint8_t(s);
                ms[n_act] = src.m;
                ls[n_act] = src.l;
                if (src.m > m_max) {
                    m_max = src.m;
                }
                ++n_act;
            }
            if (n_act > 0u) {
                const float lh = dec_qsa_sfpu_merge_slots(slots, ms, ls, n_act, m_max, TT_DEC_L1_SCRATCH_ADDR);
                const uint32_t mp_l1 = TT_DEC_L1_EXTRA_ADDR + 0x9000u;
                auto *mp = (DecQsaPart *)mp_l1;
                mp->m = m_max;
                mp->l = lh;
                sfpu_pack_blocks(0u, 4u, mp_l1 + uint32_t(offsetof(DecQsaPart, o)));
                TTI_SETADC(1u, 0u, 2u, 0u);
                FENCE_L1();
                const uint32_t noc = (g_cfg.is_silicon && (g & 1u)) ? NOC1_BASE : NOC0_BASE;
                post_sequenced_on(noc, g_cfg.helper_coords[qh], TT_DEC_L1_SCRATCH_ADDR + g * sizeof(DecQsaPart), mp_l1,
                                  sizeof(DecQsaPart), TT_DEC_L1_HANDOFF_ADDR + (16u + g) * 16u, r_heads);
            }
        } else {
            uint8_t act_sl[TT_DEC_MAX_HELPERS];
            float act_m[TT_DEC_MAX_HELPERS], act_l[TT_DEC_MAX_HELPERS];
            uint32_t n_act = 0u;
            float m_max = -1e30f;
            if (use_tree_merge) {
                for (uint32_t g = 0u; g < 8u; ++g) {
                    const bool g_act = (ch_cnt[g] > 0u) || (pkt->tail_count > 0u && (tail_owner & 7u) == g);
                    if (!g_act) {
                        continue;
                    }
                    wait_exact(TT_DEC_L1_HANDOFF_ADDR + (16u + g) * 16u, r_heads);
                    const auto &src = *(const DecQsaPart *)(TT_DEC_L1_SCRATCH_ADDR + g * sizeof(DecQsaPart));
                    if (src.l == 0.0f) {
                        continue;
                    }
                    act_sl[n_act] = uint8_t(g);
                    act_m[n_act] = src.m;
                    act_l[n_act] = src.l;
                    if (src.m > m_max) {
                        m_max = src.m;
                    }
                    ++n_act;
                }
            } else {
                for (uint32_t wi = 0u; wi < nh; ++wi) {
                    if (!wi_active(wi)) {
                        continue;
                    }
                    if (wi != h) {
                        wait_exact(TT_DEC_L1_HANDOFF_ADDR + wi * 16u, r_heads);
                    }
                    const auto &src = *(const DecQsaPart *)(TT_DEC_L1_SCRATCH_ADDR + wi * sizeof(DecQsaPart));
                    if (src.l == 0.0f) {
                        continue;
                    }
                    act_sl[n_act] = uint8_t(wi);
                    act_m[n_act] = src.m;
                    act_l[n_act] = src.l;
                    if (src.m > m_max) {
                        m_max = src.m;
                    }
                    ++n_act;
                }
            }
            const float lh = dec_qsa_sfpu_merge_slots(act_sl, act_m, act_l, n_act, m_max, TT_DEC_L1_SCRATCH_ADDR);
            const float inv_l = (lh > 0.0f) ? q38_recipf(lh) : 0.0f;
            const uint32_t bf16 = uint32_t(DataFormat::BF16);
            cfg(1u, (bf16 << 17) | (bf16 << 21) | (bf16 << 25) | (1u << 29));
            cfg(70u, 0x00000551u);
            cfg(12u, 32u << 16);
            (void)PHYS_RD32(TENSIX_CFG_BASE + 70u * 4u);
            sfpu_unpack_bf16_to_dst(TT_DEC_L1_SUB_BUF_ADDR + 96u * 32u + h * 512u, 256u, 16u);
            for (uint32_t b = 0u; b < 4u; ++b) {
                for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                    const uint32_t r = b * 4u + eo;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 16u + r));
                    sfpu_sigmoid_lreg0();
                    sfpu_load_f32_imm<1u>(inv_l);
                    TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r));
                    TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r));
                }
            }
            const uint32_t out512 = TT_DEC_L1_EXTRA_ADDR + 0x9000u;
            sfpu_pack_blocks(0u, 4u, out512);
            TTI_SETADC(1u, 0u, 2u, 0u);
            FENCE();
            round_contribute(out512, TT_DEC_L1_ROUND_STAGE_ADDR + h * 512u, 512u, h, r_heads);
        }
    }
    // Helpers 103..111 pack & write slot==3 BFP8 KV + idx_k to DRAM concurrently, synchronized via r_out!
    dec_qsa_async_pack_slot3(ld, gd, r_heads, r_out, blocks);
}

[[gnu::noinline]] static uint32_t run_qsa_step(const DecLayerDesc &ld, const DecGlobalDesc &gd, uint32_t pos,
                                               bool use_bfp4, bool prefetched_proj, bool use_l1_tail = false,
                                               const DecGrDesc *next_gr = nullptr) {
    const uint32_t r_proj = ++g_round;
    const uint32_t r_prep = ++g_round;
    const uint32_t r_idx_go = ++g_round;
    const uint32_t r_idx_base = g_round + 1u;
    g_round += 18u; // Reserve 18 rounds for up to 8 16-bin radix passes + final emit!
    const uint32_t r_pkt = ++g_round;
    const uint32_t r_heads = ++g_round;
    const uint32_t r_out = ++g_round;

    const uint32_t num_complete = (pos + 1u) / TT_Q38_KV_BLOCK_TOKS;
    const uint32_t tail_cnt = (pos + 1u) % TT_Q38_KV_BLOCK_TOKS;
    const uint32_t blocks = 160u / g_cfg.num_chips;
    const uint32_t out_tasks = blocks * 2u;
    const uint32_t out_half_k = (g_cfg.num_chips * TT_Q38_QSA_Q_DIM) / 2u; // 3072 (4ch) or 768 (1ch)
    const uint32_t out_half_bytes = out_half_k * 17u;
    constexpr uint32_t kProjSb = TT_Q38_DIM * 17u;
    constexpr uint32_t kParamOff = 0x2200u; // 1536 B param0 + 256 B rope
    const bool l1_tail = use_l1_tail && (g_cfg.num_leads >= 4u) && (ld.sub_idx < 12u);

    if (g_cfg.is_lead) {
        uint32_t sel_cnt = 0u;
        if (g_cfg.core_idx == 0u) {
            noc_read_async(g_cfg.dram_coord[0], ld.param0_addr, TT_DEC_L1_SUB_BUF_ADDR + kParamOff, 1536u, ID_SYNC);
            noc_read_async(g_cfg.dram_coord[0], gd.rope_addr + pos * 256u, TT_DEC_L1_SUB_BUF_ADDR + kParamOff + 1536u,
                           256u, ID_SYNC);
            if (!l1_tail) {
                noc_read_async(g_cfg.dram_coord[0], ld.aux_state_addr, TT_DEC_L1_SCRATCH_ADDR, sizeof(DecQsaTail),
                               ID_SYNC);
            }
            round_collect(ld.proj_strips, r_proj);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            FENCE();
            mcast_all_src_dst(TT_DEC_L1_ROUND_STAGE_ADDR, TT_DEC_L1_SUB_BUF_ADDR, ld.proj_strips * 32u);
            mcast_all_src_dst(TT_DEC_L1_SUB_BUF_ADDR + kParamOff, TT_DEC_L1_SUB_BUF_ADDR + kParamOff, 1792u);
            round_release(r_proj);

            const uint32_t eff_complete =
                ((pos & 3u) == 3u && l1_tail && g_cfg.num_helpers >= 112u && !use_bfp4) ? (pos >> 2) : num_complete;
            const bool need_idx = (eff_complete > TT_Q38_IDX_TOP_BLOCKS);
            // Zero unused rows 4..7 of tiled idx_q (SUB_BUF+0x3800) OVERLAPPED while helpers run r_prep (0 us!)
            if (need_idx) {
                for (uint32_t kt = 0u; kt < 8u; ++kt) {
                    auto *z = (uint32_t *)(TT_DEC_L1_SUB_BUF_ADDR + 0x3800u + kt * 256u + 128u);
                    for (uint32_t w = 0u; w < 32u; ++w) {
                        z[w] = 0u;
                    }
                }
            }
            round_collect(need_idx ? 11u : 7u, r_prep);
            dec_qsa_root_update_tail(ld, gd, pos, use_bfp4, num_complete, tail_cnt, l1_tail);
            if (need_idx) {
                mcast_all_src_dst(TT_DEC_L1_SUB_BUF_ADDR + 0x3800u, TT_DEC_L1_SUB_BUF_ADDR + 0x3800u, 2048u);
                round_release(r_idx_go);
                dec_qsa_radix_root(r_idx_base, eff_complete, (DecQsaPkt *)TT_DEC_L1_QSA_PKT_ADDR);
            }
            const auto *pkt = (const DecQsaPkt *)TT_DEC_L1_QSA_PKT_ADDR;
            sel_cnt = pkt->selected_count;
            const uint32_t pkt_bytes = uint32_t(offsetof(DecQsaPkt, selected_blocks)) + ((sel_cnt + 31u) & ~31u) * 2u;
            mcast_all_src_dst(TT_DEC_L1_QSA_PKT_ADDR, TT_DEC_L1_QSA_PKT_ADDR, pkt_bytes);
            round_release(r_pkt);

            // Global Round 5: 6 gated Q heads x 512 B = 3072 B/chip -> 12288 B at SUB_BUF!
            round_gather_equal(6u, TT_DEC_L1_SUB_BUF_ADDR, 6u * 512u, r_heads);
            // Global Round 6: 40 o_proj blocks x 32 B = 1280 B/chip -> 5120 B at X_ACT
            // (+ 3 completion signals from async slot==3 pack helpers 103/104/108 so DRAM writes finish before return!)
            const bool async_slot3 = ((pos & 3u) == 3u && l1_tail && g_cfg.num_helpers >= 112u && !use_bfp4);
            round_gather_equal(blocks + (async_slot3 ? 3u : 0u), TT_DEC_L1_X_ACT_ADDR, blocks * 32u, r_out);
            wait_round(r_out);
        } else {
            wait_round(r_out);
        }
        return sel_cnt;
    }

    const uint32_t h = g_cfg.helper_idx;
    const uint32_t nh = g_cfg.num_helpers;
    const uint32_t p_cnt = (ld.proj_strips > h) ? ((ld.proj_strips - 1u - h) / nh + 1u) : 0u;
    if (p_cnt > 0u) {
        mvmul_setup_row1(TT_Q38_WFMT_BFP8, TT_Q38_DIM / 16u, TT_DEC_L1_X_ACT_ADDR, false);
        if (!prefetched_proj) {
            noc_read_async(g_cfg.dram_coord[h & 7u], ld.proj_dram_addr + (h >> 3) * kProjSb, TT_DEC_L1_W_STAGE_ADDR,
                           kProjSb, 0u);
        }
        if (p_cnt > 1u) {
            const uint32_t s1 = h + nh;
            noc_read_async(g_cfg.dram_coord[s1 & 7u], ld.proj_dram_addr + (s1 >> 3) * kProjSb,
                           TT_DEC_L1_W_STAGE_ADDR + TT_DEC_W_SLOT_STRIDE, kProjSb, 1u);
        }
        for (uint32_t i = 0u; i < p_cnt; ++i) {
            const uint32_t s = h + i * nh;
            const uint32_t slot = i & 1u;
            uint32_t stage = TT_DEC_L1_W_STAGE_ADDR + slot * TT_DEC_W_SLOT_STRIDE;
            if (i == 0u && prefetched_proj) {
                noc_wait_id(NOC0_BASE, ID_PREFETCH);
                stage = TT_DEC_L1_W_PREFETCH_ADDR;
            } else {
                noc_wait_id(NOC0_BASE, slot);
            }
            uint32_t nc = 0u, na = 0u, nb = 0u, nslot = slot;
            if (i + 2u < p_cnt) {
                const uint32_t ns = h + (i + 2u) * nh;
                nc = g_cfg.dram_coord[ns & 7u];
                na = ld.proj_dram_addr + (ns >> 3) * kProjSb;
                nb = kProjSb;
                if (i == 0u && prefetched_proj) {
                    nslot = 0u;
                }
            }
            const uint32_t out_l1 = TT_DEC_L1_SCRATCH_ADDR + i * 64u;
            if (i == 0u && prefetched_proj && nb != 0u) {
                mvmul_strip_row1<false>(stage, out_l1, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP8);
                noc_read_async(nc, na, TT_DEC_L1_W_STAGE_ADDR, nb, 0u);
            } else {
                mvmul_strip_row1<false>(stage, out_l1, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP8, nc, na, nb, nslot);
            }
            round_contribute(out_l1, TT_DEC_L1_ROUND_STAGE_ADDR + s * 32u, 32u, s, r_proj);
        }
    }
    wait_round(r_proj);

    // 2. Parallel SFPU norm + RoPE (0..5: Q, 6: K+V+idx_k; when need_idx: 7..10: idx_q BF16 tiled directly to Root!).
    const uint32_t eff_complete =
        ((pos & 3u) == 3u && l1_tail && nh >= 112u && !use_bfp4) ? (pos >> 2) : num_complete;
    const bool need_idx = (eff_complete > TT_Q38_IDX_TOP_BLOCKS);
    const uint32_t prep_jobs = need_idx ? 11u : 7u;
    const uint32_t qn_w_addr = TT_DEC_L1_SUB_BUF_ADDR + kParamOff;
    const uint32_t kn_w_addr = qn_w_addr + 512u;
    const uint32_t iqn_w_addr = kn_w_addr + 512u;
    const auto *rope_cur = (const float *)(TT_DEC_L1_SUB_BUF_ADDR + kParamOff + 1536u);
    const uint32_t q_base = TT_DEC_L1_SUB_BUF_ADDR;
    const uint32_t kv_base = q_base + 192u * 32u;
    const uint32_t iqk_base = q_base + 224u * 32u;
    for (uint32_t job = h, ji = 0u; job < prep_jobs; job += nh, ++ji) {
        const uint32_t buf_l1 = TT_DEC_L1_SCRATCH_ADDR + ji * 2560u;
        if (job < 6u) {
            sfpu_qsa_norm_rope(q_base + job * 512u, qn_w_addr, 256u, rope_cur, buf_l1);
            round_contribute(buf_l1, TT_DEC_L1_QSA_PKT_ADDR + uint32_t(offsetof(DecQsaPkt, q)) + job * 1024u, 1024u,
                             job, r_prep);
        } else if (job == 6u) {
            sfpu_qsa_norm_rope(kv_base, kn_w_addr, 256u, rope_cur, buf_l1);
            // Unpack V[256] + idx_k[128] BF16 -> FP32 via hardware SFPU (~0.3 us vs 3 us scalar!).
            sfpu_setup_f32(false);
            sfpu_unpack_bf16_to_dst(kv_base + 512u, 256u, 0u);
            sfpu_unpack_bf16_to_dst(iqk_base + 1024u, 128u, 16u);
            TTI_STALLWAIT(STALL_PACK, WAIT_FPU);
            sfpu_pack_blocks(0u, 6u, buf_l1 + 1024u);
            TTI_SETADC(1u, 0u, 2u, 0u);
            FENCE();
            round_contribute(buf_l1, TT_DEC_L1_SCRATCH_ADDR + sizeof(DecQsaTail), 640u * 4u, job, r_prep);
        } else {
            const uint32_t ih = job - 7u;
            sfpu_qsa_norm_rope(iqk_base + ih * 256u, iqn_w_addr, 128u, rope_cur, buf_l1);
            // Convert 128 FP32 -> BF16 (4-unrolled pipelined loads) & write directly to Root's tiled idx_q!
            const auto *fp = (const float *)buf_l1;
            const uint32_t bf_l1 = buf_l1 + 512u;
            auto *bp = (uint16_t *)bf_l1;
            for (uint32_t d = 0u; d < 128u; d += 4u) {
                const float f0 = fp[d + 0u], f1 = fp[d + 1u], f2 = fp[d + 2u], f3 = fp[d + 3u];
                bp[d + 0u] = q38_f32_to_bf16(f0);
                bp[d + 1u] = q38_f32_to_bf16(f1);
                bp[d + 2u] = q38_f32_to_bf16(f2);
                bp[d + 3u] = q38_f32_to_bf16(f3);
            }
            FENCE_L1();
            const uint32_t noc = (g_cfg.is_silicon && (job & 1u)) ? NOC1_BASE : NOC0_BASE;
            for (uint32_t kt = 0u; kt < 7u; ++kt) {
                noc_write_async_on(noc, g_cfg.root_noc0, TT_DEC_L1_SUB_BUF_ADDR + 0x3800u + kt * 256u + ih * 32u,
                                   bf_l1 + kt * 32u, 32u, 0u);
            }
            post_sequenced_on(noc, g_cfg.root_noc0, TT_DEC_L1_SUB_BUF_ADDR + 0x3800u + 7u * 256u + ih * 32u,
                              bf_l1 + 7u * 32u, 32u, TT_DEC_L1_ROUND_SEQ_ADDR + job * 16u, r_prep);
        }
    }

    if (need_idx) {
        wait_round(r_idx_go);
        dec_qsa_radix_helper(ld.idx_k_addr, eff_complete, r_idx_base);
    }
    wait_round(r_pkt);

    // 3. Direct-BFP8-UNPACR 6-head SFPU attention + o_proj prefetch (queued AFTER 2 KB KV reads!) + 6-head merge!
    const bool prefetched_out = (h < out_tasks);
    dec_qsa_attn_worker(ld, gd, use_bfp4, r_heads, r_out, blocks, out_tasks, out_half_bytes);
    wait_round(r_heads);

    // 4. o_proj: 40 blocks/chip x 2 K-halves (K=3072 BFP8-LoFi on 4ch, zero-copy half==0 + pipelined merge)!
    const uint32_t half_parts = TT_DEC_L1_SCRATCH_ADDR + 0x4000u;
    for (uint32_t t = h; t < out_tasks; t += nh) {
        const uint32_t blk = t >> 1;
        const uint32_t half = t & 1u;
        uint32_t stage = TT_DEC_L1_W_STAGE_ADDR;
        if (t == h && prefetched_out) {
            noc_wait_id(NOC0_BASE, ID_PREFETCH);
            stage = TT_DEC_L1_W_PREFETCH_ADDR;
        } else {
            noc_read_async(g_cfg.dram_coord[t & 7u], ld.out_dram_addr + (t >> 3) * out_half_bytes, stage,
                           out_half_bytes, 0u);
            noc_wait_id(NOC0_BASE, 0u);
        }
        mvmul_setup_row1(TT_Q38_WFMT_BFP8, out_half_k / 16u, TT_DEC_L1_SUB_BUF_ADDR + half * out_half_k * 2u, true);
        const uint32_t owner_h = (blk * 2u) % nh;
        const uint32_t dst_p = half_parts + (blk * 2u + half) * 64u;
        const bool use_2seg = (ld.out_is_2seg != 0u && g_cfg.num_chips == 4u);
        if (owner_h == h) {
            mvmul_strip_row1<false>(stage, dst_p, out_half_k / 16u, TT_Q38_WFMT_BFP8, 0u, 0u, 0u, 0u, use_2seg);
        } else {
            const uint32_t out_tmp = TT_DEC_L1_SCRATCH_ADDR + (t / nh) * 64u;
            mvmul_strip_row1<false>(stage, out_tmp, out_half_k / 16u, TT_Q38_WFMT_BFP8, 0u, 0u, 0u, 0u, use_2seg);
            post_sequenced(g_cfg.helper_coords[owner_h], dst_p, out_tmp, 64u,
                           TT_DEC_L1_HANDOFF_ADDR + (blk % 120u) * 16u, r_out);
        }
    }
    for (uint32_t blk = 0u; blk < blocks; ++blk) {
        if (((blk * 2u) % nh) != h) {
            continue;
        }
        if (((blk * 2u + 1u) % nh) != h) {
            wait_exact(TT_DEC_L1_HANDOFF_ADDR + (blk % 120u) * 16u, r_out);
        }
        const auto *p0 = (const float *)(half_parts + (blk * 2u) * 64u);
        const auto *p1 = (const float *)(half_parts + (blk * 2u + 1u) * 64u);
        const uint32_t out32 = TT_DEC_L1_SCRATCH_ADDR + 0x1000u + (blk / nh) * 64u;
        auto *op = (uint16_t *)out32;
        for (uint32_t i = 0u; i < 16u; i += 4u) {
            const float a0 = p0[i + 0u], a1 = p0[i + 1u], a2 = p0[i + 2u], a3 = p0[i + 3u];
            const float b0 = p1[i + 0u], b1 = p1[i + 1u], b2 = p1[i + 2u], b3 = p1[i + 3u];
            op[i + 0u] = q38_f32_to_bf16(a0 + b0);
            op[i + 1u] = q38_f32_to_bf16(a1 + b1);
            op[i + 2u] = q38_f32_to_bf16(a2 + b2);
            op[i + 3u] = q38_f32_to_bf16(a3 + b3);
        }
        round_contribute(out32, TT_DEC_L1_ROUND_STAGE_ADDR + blk * 32u, 32u, blk, r_out);
    }
    if (next_gr) {
        gr_prefetch_down(*next_gr);
    }
    wait_round(r_out);
    return 0u;
}

} // namespace q38dec
