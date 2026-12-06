// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Tensix SFPU 6-head simultaneous QSA Attention + Tensix FPU 16-block Indexer (Wave 6C):
// - `qsa_sfpu_attn_blocks`: holds Q[6][256] in Dst[0..95], O[6][256] in Dst[96..191], K/V[4][256] in Dst[192..255];
//   computes all 6 Q-heads x 4 tokens in 32-wide FP32 SFPU (~9x faster at 512 selected blocks!).
// - `qsa_fpu_indexer_scan`: runs 16-block BF16 MVMUL (4 idx_q heads x 16 idx_k blocks per 4 KB strip) on Tensix FPU
//   (~30x faster at 32K/128K -> ~0.25 ms total across 12 QSA layers at 128K!).
#pragma once

#include "qwen38_brisc_qsa_helpers.h"
#include "qwen38_brisc_sfpu_ops.h"

namespace q38fw {

[[gnu::noinline]] static void qsa_unpack_bfp8_half_lut(const uint8_t *raw_1088, float *out_1024, const float lut[256]) {
    uint32_t words[TT_Q38_KV_BFP8_HALF_BYTES / 4u]; // 1088 B in 1-cycle LDM
    const auto *sw = (const uint32_t *)raw_1088;
    for (uint32_t i = 0u; i < TT_Q38_KV_BFP8_HALF_BYTES / 4u; i += 4u) {
        words[i + 0u] = sw[i + 0u];
        words[i + 1u] = sw[i + 1u];
        words[i + 2u] = sw[i + 2u];
        words[i + 3u] = sw[i + 3u];
    }
    const auto *b = (const uint8_t *)words;
    const uint8_t *exps = b;
    const uint8_t *data = b + 64u;
    for (uint32_t sec = 0u; sec < 64u; ++sec) {
        const uint8_t exp = exps[sec];
        float *dp = out_1024 + sec * 16u;
        if (exp <= 6u) {
            for (uint32_t i = 0u; i < 16u; i += 4u) {
                dp[i + 0u] = 0.0f;
                dp[i + 1u] = 0.0f;
                dp[i + 2u] = 0.0f;
                dp[i + 3u] = 0.0f;
            }
            continue;
        }
        const float scale = q38_u32_to_f32(uint32_t(exp - 6u) << 23);
        const uint8_t *sp = data + sec * 16u;
        for (uint32_t i = 0u; i < 16u; i += 4u) {
            dp[i + 0u] = scale * lut[sp[i + 0u]];
            dp[i + 1u] = scale * lut[sp[i + 1u]];
            dp[i + 2u] = scale * lut[sp[i + 2u]];
            dp[i + 3u] = scale * lut[sp[i + 3u]];
        }
    }
}

static inline void qsa_sfpu_setup_f32() {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(18u, 1u);
    cfg(70u, 0x00000001u); // FP32 pack output
    cfg(71u, 0u);
    cfg(12u, 64u << 16);
    cfg(64u, (64u << 16) | 0x10u | fp32);
    cfg(65u, 1u);
    cfg(72u, fp32 | (1u << 11));
    cfg(73u, 0x11u);
    cfg(86u, (64u << 16) | 64u);
    TTI_SETC16(5u, 0u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 1u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
    TTI_SETADC(4u, 0u, 1u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
}

static inline void qsa_sfpu_unpack_blocks(uint32_t l1_addr, uint32_t blocks, uint32_t dst_row) {
    set_base_cfg(L1Base::Unpack0, l1_addr);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
    FENCE();
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, blocks * 64u - 1u));
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
    tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, dst_row * 4u));
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
}

static inline void qsa_sfpu_pack_blocks(uint32_t dst_row, uint32_t blocks, uint32_t out_l1) {
    set_base_cfg(L1Base::Pack, out_l1);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    for (uint32_t b = 1u; b < blocks; ++b) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    wait_tensix(WAIT_PACK);
}

// Process 1..4 tokens (already unpacked into FP32 `k_l1` and `v_l1`, 4096 B each) across ALL 6 Q-heads
// simultaneously in Dst! Q[6][256] is in Dst[0..95], O[6][256] is in Dst[96..191].
static inline void qsa_sfpu_add_blk_6heads(uint32_t k_l1, uint32_t v_l1, uint32_t red_l1, uint32_t ntoks,
                                           float mh[6], float lh[6]) {
    // 1. Unpack K[ntoks][256] into Dst[192..255] (16 blocks = 64 rows).
    qsa_sfpu_unpack_blocks(k_l1, ntoks * 4u, 192u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);

    // 2. Compute 6 heads x ntoks dot products -> store 32-lane partials at Dst[256..303].
    for (uint32_t t = 0u; t < ntoks; ++t) {
        const uint32_t kb = 192u + t * 16u;
        tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, kb + 0u));
        tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, kb + 2u));
        tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, kb + 4u));
        tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, kb + 6u));
        for (uint32_t h = 0u; h < 6u; ++h) {
            const uint32_t qb = h * 16u;
            const uint32_t idx = t * 6u + h;
            const uint32_t pb = 256u + (idx >> 1) * 4u + (idx & 1u) * 2u;
            TTI_SFPLOADI(0u, 0u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, qb + 0u));
            TTI_SFPMAD(4u, 1u, 0u, 0u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, qb + 2u));
            TTI_SFPMAD(5u, 1u, 0u, 0u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, qb + 4u));
            TTI_SFPMAD(6u, 1u, 0u, 0u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, qb + 6u));
            TTI_SFPMAD(7u, 1u, 0u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, pb));
        }
        tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, kb + 8u));
        tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, kb + 10u));
        tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, kb + 12u));
        tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, kb + 14u));
        for (uint32_t h = 0u; h < 6u; ++h) {
            const uint32_t qb = h * 16u;
            const uint32_t idx = t * 6u + h;
            const uint32_t pb = 256u + (idx >> 1) * 4u + (idx & 1u) * 2u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, pb));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, qb + 8u));
            TTI_SFPMAD(4u, 1u, 0u, 0u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, qb + 10u));
            TTI_SFPMAD(5u, 1u, 0u, 0u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, qb + 12u));
            TTI_SFPMAD(6u, 1u, 0u, 0u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, qb + 14u));
            TTI_SFPMAD(7u, 1u, 0u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, pb));
        }
    }

    // 3. Reduce 6 groups of 4 scores (24 scores total) -> Dst[256, 260, 264, 268, 272, 276] (BH SFPNOP clean!).
    const uint32_t ng = (ntoks * 6u + 3u) >> 2; // <= 6 groups
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint32_t base = 256u + g * 8u;
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, base + 0u));
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, base + 2u));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, base + 4u));
        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, base + 6u));
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
        TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        TTI_SFPNOP;
        TTI_SFPSHFT2(0u, 0u, 1u, 3u);
        TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
        TTI_SFPNOP;
        TTI_SFPSHFT2(0u, 0u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
        TTI_SFPNOP;
        TTI_SFPSHFT2(0u, 0u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 256u + g * 4u));
    }
    qsa_sfpu_pack_blocks(256u, ng, red_l1);
    FENCE();

    // 4. Block-4 online softmax weights for all 6 heads!
    const auto *rf = (const float *)red_l1;
    float o_sc[6];
    float wt[6][4];
    for (uint32_t h = 0u; h < 6u; ++h) {
        float sc[4];
        float m_blk = -1e30f;
        for (uint32_t t = 0u; t < ntoks; ++t) {
            const uint32_t idx = t * 6u + h;
            const float s = rf[(idx >> 2) * 64u + (idx & 3u) * 16u] * kInvSqrt256;
            sc[t] = s;
            if (s > m_blk) {
                m_blk = s;
            }
        }
        if (lh[h] == 0.0f) {
            mh[h] = m_blk;
            o_sc[h] = 0.0f;
            float sum_w = 0.0f;
            for (uint32_t t = 0u; t < ntoks; ++t) {
                wt[h][t] = q38_expf(sc[t] - m_blk);
                sum_w += wt[h][t];
            }
            lh[h] = sum_w;
        } else if (m_blk > mh[h]) {
            o_sc[h] = q38_expf(mh[h] - m_blk);
            mh[h] = m_blk;
            float sum_w = lh[h] * o_sc[h];
            for (uint32_t t = 0u; t < ntoks; ++t) {
                wt[h][t] = q38_expf(sc[t] - m_blk);
                sum_w += wt[h][t];
            }
            lh[h] = sum_w;
        } else {
            o_sc[h] = 1.0f;
            float sum_w = lh[h];
            for (uint32_t t = 0u; t < ntoks; ++t) {
                wt[h][t] = q38_expf(sc[t] - mh[h]);
                sum_w += wt[h][t];
            }
            lh[h] = sum_w;
        }
    }

    // 5. Unpack V[ntoks][256] into Dst[192..255] and update O[0..5] in Dst[96..191]!
    qsa_sfpu_unpack_blocks(v_l1, ntoks * 4u, 192u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    for (uint32_t c = 0u; c < 8u; ++c) {
        const uint32_t off = c * 2u;
        for (uint32_t t = 0u; t < ntoks; ++t) {
            tensix_instruction(TT_OP_SFPLOAD(4u + t, 3u, 0u, 192u + t * 16u + off));
        }
        for (uint32_t h = 0u; h < 6u; ++h) {
            const uint32_t ob = 96u + h * 16u + off;
            if (o_sc[h] == 0.0f) {
                TTI_SFPLOADI(0u, 0u, 0u);
            } else if (o_sc[h] == 1.0f) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ob));
            } else {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ob));
                const uint32_t sb = q38_f32_to_u32(o_sc[h]);
                tensix_instruction(TT_OP_SFPLOADI(1u, 8u, sb >> 16));
                tensix_instruction(TT_OP_SFPLOADI(1u, 10u, sb & 0xFFFFu));
                TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            }
            for (uint32_t t = 0u; t < ntoks; ++t) {
                const uint32_t wb = q38_f32_to_u32(wt[h][t]);
                tensix_instruction(TT_OP_SFPLOADI(1u, 8u, wb >> 16));
                tensix_instruction(TT_OP_SFPLOADI(1u, 10u, wb & 0xFFFFu));
                tensix_instruction(TT_OP_SFPMAD(4u + t, 1u, 0u, 0u, 0u));
            }
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ob));
        }
    }
    // Drain SFPU reads of Dst[192..255] before caller overwrites k_l1/v_l1 or issues next UNPACR!
    wait_tensix(WAIT_SFPU);
}

// Isolated LDM stack frame (4 KB) so glob_heap[512] never shares stack with qsa_attn's LDM arrays!
[[gnu::noinline]] static void qsa_merge_glob_heap_ldm(uint32_t ch_src_base, uint32_t ch_stride, QsaAttnPkt *pkt) {
    QsaIdxCand glob_heap[TT_Q38_IDX_TOP_BLOCKS];
    uint32_t glob_sz = 0u;
    for (uint32_t ci = 0u; ci < TT_Q38_DRAM_CHANNELS; ++ci) {
        const uint32_t saddr = ch_src_base + ci * ch_stride;
        const uint32_t cnt = *(const uint32_t *)saddr;
        const auto *cands = (const QsaIdxCand *)(saddr + 16u);
        for (uint32_t i = 0u; i < cnt; ++i) {
            qsa_heap_push(glob_heap, glob_sz, TT_Q38_IDX_TOP_BLOCKS, cands[i].score, cands[i].blk);
        }
    }
    pkt->selected_count = glob_sz;
    for (uint32_t i = 0u; i < glob_sz; ++i) {
        pkt->selected_blocks[i] = glob_heap[i].blk;
    }
}

// Sibling noinline FPU 16-block indexer + 2-level 8-channel merge (returns ch_stride so caller calls glob merge after
// popping this frame, keeping peak BRISC stack strictly <= 4.7 KB << 8 KB!).
[[gnu::noinline]] static uint32_t qsa_run_fpu_indexer(uint32_t idx_k_blocks_addr, uint32_t num_complete,
                                                      uint32_t sub_cnt) {
    const uint32_t dnoc = noc_base(g_cfg.dram_noc);
    const uint32_t ch = g_cfg.dram_ch;
    const uint32_t ch_blks = (num_complete > ch) ? ((num_complete - 1u - ch) / 8u + 1u) : 0u;
    const uint32_t total_g = (ch_blks + 15u) >> 4;
    const uint32_t gcnt = (total_g > g_cfg.dram_sub) ? ((total_g - 1u - g_cfg.dram_sub) / sub_cnt + 1u) : 0u;
    const bool use_small_cap = (sub_cnt >= 8u);
    const uint32_t loc_cap = use_small_cap ? 48u : TT_Q38_IDX_TOP_BLOCKS;
    QsaIdxCand loc_ldm[48];
    QsaIdxCand *loc_heap = use_small_cap ? loc_ldm : (QsaIdxCand *)(TT_Q38_SCRATCH_KV_BUF + 0x4000u);
    uint32_t loc_sz = 0u;

    if (gcnt > 0u) {
        const uint32_t idx_base = idx_k_blocks_addr & ~63u;
        constexpr uint32_t kStripBytes = 4096u;
        mvmul_setup(TT_Q38_WFMT_BF16, 8u, TT_Q38_L1_NORM_W_ADDR + 0x1000u, true, false);
        for (uint32_t i = 0u; i < 2u && i < gcnt; ++i) {
            const uint32_t slot = i & 1u;
            const uint32_t g = g_cfg.dram_sub + i * sub_cnt;
            noc_read_chunked_async(dnoc, g_cfg.dram_coord, idx_base + g * kStripBytes,
                                   TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE, kStripBytes, slot, 0u);
        }
        for (uint32_t i = 0u; i < gcnt; ++i) {
            const uint32_t slot = i & 1u;
            noc_wait_id(dnoc, slot);
            const uint32_t stage = TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE;
            const uint32_t ng = g_cfg.dram_sub + (i + 2u) * sub_cnt;
            const uint32_t naddr = (i + 2u < gcnt) ? (idx_base + ng * kStripBytes) : 0u;
            const uint32_t nbytes = (i + 2u < gcnt) ? kStripBytes : 0u;
            mvmul_one_strip<true, false>(stage, TT_Q38_SCRATCH_Y_LOCAL, 8u, TT_Q38_WFMT_BF16, dnoc, naddr, nbytes,
                                         slot);
            const auto *y = (const float *)TT_Q38_SCRATCH_Y_LOCAL;
            const uint32_t g = g_cfg.dram_sub + i * sub_cnt;
            const uint32_t lb0 = g * 16u;
            const uint32_t cnt = (ch_blks - lb0 < 16u) ? (ch_blks - lb0) : 16u;
            for (uint32_t j = 0u; j < cnt; ++j) {
                float total = 0.0f;
                const float d0 = y[0u * 16u + j];
                const float d1 = y[1u * 16u + j];
                const float d2 = y[2u * 16u + j];
                const float d3 = y[3u * 16u + j];
                if (d0 > 0.0f) {
                    total += d0;
                }
                if (d1 > 0.0f) {
                    total += d1;
                }
                if (d2 > 0.0f) {
                    total += d2;
                }
                if (d3 > 0.0f) {
                    total += d3;
                }
                qsa_heap_push(loc_heap, loc_sz, loc_cap, total * kInvSqrt128, (lb0 + j) * 8u + ch);
            }
        }
    }

    if (use_small_cap) {
        const uint32_t ch_ldr = g_cfg.dram_ch * sub_cnt;
        constexpr uint32_t kSubStride = 16u + 48u * sizeof(QsaIdxCand); // 400 B
        const uint32_t dst_slot = TT_Q38_SCRATCH_KV_BUF + 0x4000u + g_cfg.dram_sub * kSubStride;
        const uint32_t stg_addr = TT_Q38_SCRATCH_Y_LOCAL;
        *(uint32_t *)stg_addr = loc_sz;
        auto *stg_c = (QsaIdxCand *)(stg_addr + 16u);
        for (uint32_t i = 0u; i < loc_sz; ++i) {
            stg_c[i] = loc_heap[i];
        }
        if (g_cfg.worker_idx == ch_ldr) {
            *(uint32_t *)dst_slot = loc_sz;
            auto *dp = (QsaIdxCand *)(dst_slot + 16u);
            for (uint32_t i = 0u; i < loc_sz; ++i) {
                dp[i] = loc_heap[i];
            }
        } else {
            noc_write_sync(gather_noc(), g_cfg.worker_coords[ch_ldr], dst_slot, stg_addr,
                           16u + loc_sz * sizeof(QsaIdxCand));
        }
        sync_chip();

        constexpr uint32_t kChCap = 128u;
        constexpr uint32_t kChStride = 16u + kChCap * sizeof(QsaIdxCand); // 1040 B
        if (g_cfg.dram_sub == 0u) {
            QsaIdxCand ch_heap[kChCap];
            uint32_t ch_sz = 0u;
            for (uint32_t sub = 0u; sub < sub_cnt; ++sub) {
                const uint32_t saddr = TT_Q38_SCRATCH_KV_BUF + 0x4000u + sub * kSubStride;
                const uint32_t cnt = *(const uint32_t *)saddr;
                const auto *cands = (const QsaIdxCand *)(saddr + 16u);
                for (uint32_t i = 0u; i < cnt; ++i) {
                    qsa_heap_push(ch_heap, ch_sz, kChCap, cands[i].score, cands[i].blk);
                }
            }
            const uint32_t dst_ch = TT_Q38_SCRATCH_Y_LOCAL + ch * kChStride;
            if (g_cfg.worker_idx == 0u) {
                *(uint32_t *)dst_ch = ch_sz;
                auto *dp = (QsaIdxCand *)(dst_ch + 16u);
                for (uint32_t i = 0u; i < ch_sz; ++i) {
                    dp[i] = ch_heap[i];
                }
            } else {
                const uint32_t stg2 = TT_Q38_SCRATCH_KV_BUF + 0x8000u;
                *(uint32_t *)stg2 = ch_sz;
                auto *sp = (QsaIdxCand *)(stg2 + 16u);
                for (uint32_t i = 0u; i < ch_sz; ++i) {
                    sp[i] = ch_heap[i];
                }
                noc_write_posted_coord(dst_ch, stg2, 16u + ch_sz * sizeof(QsaIdxCand));
            }
        }
        sync_chip();
        return kChStride;
    } else {
        // Low-worker fallback (e.g. 8-worker ttsim): every worker sends full top-512 to worker 0!
        constexpr uint32_t kFullStride = 16u + TT_Q38_IDX_TOP_BLOCKS * sizeof(QsaIdxCand); // 4112 B
        const uint32_t dst_slot = TT_Q38_SCRATCH_Y_LOCAL + g_cfg.worker_idx * kFullStride;
        auto *hdr = (uint32_t *)(TT_Q38_SCRATCH_KV_BUF + 0x3FC0u);
        hdr[0] = loc_sz;
        if (g_cfg.worker_idx == 0u) {
            *(uint32_t *)dst_slot = loc_sz;
            auto *dp = (QsaIdxCand *)(dst_slot + 16u);
            for (uint32_t i = 0u; i < loc_sz; ++i) {
                dp[i] = loc_heap[i];
            }
        } else {
            noc_write_sync(gather_noc(), g_cfg.coord_noc, dst_slot, TT_Q38_SCRATCH_KV_BUF + 0x3FC0u, 16u);
            if (loc_sz > 0u) {
                noc_write_sync(gather_noc(), g_cfg.coord_noc, dst_slot + 16u, TT_Q38_SCRATCH_KV_BUF + 0x4000u,
                               loc_sz * sizeof(QsaIdxCand));
            }
        }
        sync_chip();
        return kFullStride;
    }
}

[[gnu::noinline]] static void qsa_reduce_6head_general(uint32_t h) {
    float mh = -1e30f;
    float lh = 0.0f;
    float o_ldm[TT_Q38_QSA_HEAD_DIM];
    for (uint32_t d = 0u; d < 256u; ++d) {
        o_ldm[d] = 0.0f;
    }
    for (uint32_t w = 0u; w < g_cfg.num_workers; ++w) {
        const auto &src = *(const QsaHeadPartial *)(TT_Q38_SCRATCH_Y_LOCAL + w * sizeof(QsaHeadPartial));
        if (src.l != 0.0f) {
            qsa_head_merge_ldm(mh, lh, o_ldm, src);
        }
    }
    const float inv_l = (lh > 0.0f) ? q38_recipf(lh) : 0.0f;
    auto *oh_out = (float *)TT_Q38_SCRATCH_STATE;
    for (uint32_t d = 0u; d < 256u; ++d) {
        oh_out[d] = o_ldm[d] * inv_l;
    }
    const uint32_t dst_addr = TT_Q38_SCRATCH_KV_BUF + h * 1024u;
    if (h == 0u) {
        auto *dp = (float *)dst_addr;
        for (uint32_t d = 0u; d < 256u; ++d) {
            dp[d] = oh_out[d];
        }
    } else {
        noc_write_posted_coord(dst_addr, TT_Q38_SCRATCH_STATE, 1024u);
    }
}

// Sibling noinline attention worker stage (isolates 3 KB q_ldm/o_ldm/bfp8_lut stack frame from indexer glob_heap!).
[[gnu::noinline]] static void qsa_run_attn_workers(uint32_t state_addr, uint32_t sub_cnt, bool use_bfp4,
                                                   bool fused_qsa, bool head_split, uint32_t blk_bytes,
                                                   uint32_t half_bytes) {
    const uint32_t dnoc = noc_base(g_cfg.dram_noc);
    const auto *pkt = (const QsaAttnPkt *)TT_Q38_SCRATCH_KV_BUF;
    auto *parts = (QsaHeadPartial *)TT_Q38_SCRATCH_STATE;
    auto *raw_kv = (uint8_t *)(TT_Q38_SCRATCH_STATE + 0x2000u);
    auto *k_blk = (float *)(TT_Q38_SCRATCH_STATE + 0x3000u);
    auto *v_blk = (float *)(TT_Q38_SCRATCH_STATE + 0x4000u);
    auto *my_blks = (uint32_t *)(TT_Q38_SCRATCH_STATE + 0x7000u); // capacity 512 in L1 (never overflows!)

    float q_ldm[TT_Q38_QSA_HEAD_DIM];
    float o_ldm[TT_Q38_QSA_HEAD_DIM];
    float bfp8_lut[256];
    bool lut_ready = false;

    if (head_split) {
        uint32_t n_ch_blks = 0u;
        for (uint32_t i = 0u; i < pkt->selected_count; ++i) {
            if ((pkt->selected_blocks[i] & 7u) == g_cfg.dram_ch) {
                my_blks[n_ch_blks++] = pkt->selected_blocks[i];
            }
        }
        const uint32_t has_tail = (g_cfg.dram_ch == 0u && pkt->tail_count > 0u) ? 1u : 0u;
        const uint32_t total_items = (n_ch_blks + has_tail) * TT_Q38_QSA_Q_HEADS;
        for (uint32_t item = g_cfg.dram_sub; item < total_items; item += sub_cnt) {
            const uint32_t b_idx = item / TT_Q38_QSA_Q_HEADS;
            const uint32_t h = item - b_idx * TT_Q38_QSA_Q_HEADS;
            const float *qh = pkt->q[h];
            float mh = parts[h].m;
            float lh = parts[h].l;
            for (uint32_t d = 0u; d < 256u; ++d) {
                q_ldm[d] = qh[d];
                o_ldm[d] = (lh == 0.0f) ? 0.0f : parts[h].o[d];
            }
            if (b_idx < n_ch_blks) {
                const uint32_t blk = my_blks[b_idx];
                noc_read_sync(dnoc, g_cfg.dram_coord, state_addr + (blk >> 3) * blk_bytes,
                              TT_Q38_SCRATCH_STATE + 0x2000u, blk_bytes);
                if (use_bfp4) {
                    q38_unpack_kv4_bfp4_half(raw_kv, k_blk);
                    q38_unpack_kv4_bfp4_half(raw_kv + half_bytes, v_blk);
                    qsa_head_add_toks(mh, lh, o_ldm, q_ldm, k_blk, v_blk, TT_Q38_KV_BLOCK_TOKS);
                } else {
                    if (!lut_ready) {
                        qsa_init_bfp8_lut(bfp8_lut);
                        lut_ready = true;
                    }
                    qsa_head_add_bfp8_blk4(mh, lh, o_ldm, q_ldm, raw_kv, bfp8_lut);
                }
            } else {
                qsa_head_add_toks(mh, lh, o_ldm, q_ldm, &pkt->tail_k[0][0], &pkt->tail_v[0][0], pkt->tail_count);
            }
            parts[h].m = mh;
            parts[h].l = lh;
            for (uint32_t d = 0u; d < 256u; ++d) {
                parts[h].o[d] = o_ldm[d];
            }
        }
    } else if (fused_qsa) {
        uint32_t n_my = 0u;
        uint32_t ch_seen = 0u;
        for (uint32_t i = 0u; i < pkt->selected_count; ++i) {
            const uint32_t blk = pkt->selected_blocks[i];
            if ((blk & 7u) != g_cfg.dram_ch) {
                continue;
            }
            if ((ch_seen++ % sub_cnt) != g_cfg.dram_sub) {
                continue;
            }
            my_blks[n_my++] = blk;
        }
        const bool do_tail = (g_cfg.worker_idx == 0u && pkt->tail_count > 0u);
        if (n_my > 0u || do_tail) {
            qsa_sfpu_setup_f32();
            qsa_sfpu_unpack_blocks(TT_Q38_SCRATCH_KV_BUF + uint32_t(offsetof(QsaAttnPkt, q)), 24u, 0u);
            wait_tensix(WAIT_UNPACK0);
            float mh6[6], lh6[6];
            for (uint32_t h = 0u; h < 6u; ++h) {
                mh6[h] = -1e30f;
                lh6[h] = 0.0f;
            }
            if (n_my > 0u && !use_bfp4) {
                qsa_init_bfp8_lut(bfp8_lut);
            }
            if (n_my > 0u) {
                noc_read_chunked_async(dnoc, g_cfg.dram_coord, state_addr + (my_blks[0] >> 3) * blk_bytes,
                                       TT_Q38_SCRATCH_STATE + 0x2000u, blk_bytes, 0u, 0u);
            }
            for (uint32_t bi = 0u; bi < n_my; ++bi) {
                const uint32_t slot = bi & 1u;
                const uint32_t cur_raw = TT_Q38_SCRATCH_STATE + 0x2000u + slot * 0x1000u;
                if (bi + 1u < n_my) {
                    const uint32_t nslot = (bi + 1u) & 1u;
                    noc_read_chunked_async(dnoc, g_cfg.dram_coord, state_addr + (my_blks[bi + 1u] >> 3) * blk_bytes,
                                           TT_Q38_SCRATCH_STATE + 0x2000u + nslot * 0x1000u, blk_bytes, nslot, 0u);
                }
                noc_wait_id(dnoc, slot);
                FENCE();
                const auto *rkv = (const uint8_t *)cur_raw;
                auto *kb = (float *)(TT_Q38_SCRATCH_STATE + 0x4000u);
                auto *vb = (float *)(TT_Q38_SCRATCH_STATE + 0x5000u);
                if (use_bfp4) {
                    q38_unpack_kv4_bfp4_half(rkv, kb);
                    q38_unpack_kv4_bfp4_half(rkv + half_bytes, vb);
                } else {
                    qsa_unpack_bfp8_half_lut(rkv, kb, bfp8_lut);
                    qsa_unpack_bfp8_half_lut(rkv + half_bytes, vb, bfp8_lut);
                }
                qsa_sfpu_add_blk_6heads(TT_Q38_SCRATCH_STATE + 0x4000u, TT_Q38_SCRATCH_STATE + 0x5000u,
                                        TT_Q38_SCRATCH_STATE + 0x6000u, TT_Q38_KV_BLOCK_TOKS, mh6, lh6);
            }
            if (do_tail) {
                qsa_sfpu_add_blk_6heads(TT_Q38_SCRATCH_KV_BUF + uint32_t(offsetof(QsaAttnPkt, tail_k)),
                                        TT_Q38_SCRATCH_KV_BUF + uint32_t(offsetof(QsaAttnPkt, tail_v)),
                                        TT_Q38_SCRATCH_STATE + 0x6000u, pkt->tail_count, mh6, lh6);
            }
            for (uint32_t h = 0u; h < 6u; ++h) {
                parts[h].m = mh6[h];
                parts[h].l = lh6[h];
                qsa_sfpu_pack_blocks(96u + h * 16u, 4u,
                                     TT_Q38_SCRATCH_STATE + h * sizeof(QsaHeadPartial) +
                                         uint32_t(offsetof(QsaHeadPartial, o)));
            }
            TTI_SETADC(1u, 0u, 2u, 0u);
            FENCE();
        }
    } else {
        uint32_t ch_seen = 0u;
        for (uint32_t i = 0u; i < pkt->selected_count; ++i) {
            const uint32_t blk = pkt->selected_blocks[i];
            if ((blk & 7u) != g_cfg.dram_ch) {
                continue;
            }
            if ((ch_seen++ % sub_cnt) != g_cfg.dram_sub) {
                continue;
            }
            noc_read_sync(dnoc, g_cfg.dram_coord, state_addr + (blk >> 3) * blk_bytes,
                          TT_Q38_SCRATCH_STATE + 0x2000u, blk_bytes);
            if (use_bfp4) {
                q38_unpack_kv4_bfp4_half(raw_kv, k_blk);
                q38_unpack_kv4_bfp4_half(raw_kv + half_bytes, v_blk);
                for (uint32_t h = 0u; h < TT_Q38_QSA_Q_HEADS; ++h) {
                    const float *qh = pkt->q[h];
                    float mh = parts[h].m;
                    float lh = parts[h].l;
                    for (uint32_t d = 0u; d < 256u; ++d) {
                        q_ldm[d] = qh[d];
                        o_ldm[d] = (lh == 0.0f) ? 0.0f : parts[h].o[d];
                    }
                    qsa_head_add_toks(mh, lh, o_ldm, q_ldm, k_blk, v_blk, TT_Q38_KV_BLOCK_TOKS);
                    parts[h].m = mh;
                    parts[h].l = lh;
                    for (uint32_t d = 0u; d < 256u; ++d) {
                        parts[h].o[d] = o_ldm[d];
                    }
                }
            } else {
                if (!lut_ready) {
                    qsa_init_bfp8_lut(bfp8_lut);
                    lut_ready = true;
                }
                for (uint32_t h = 0u; h < TT_Q38_QSA_Q_HEADS; ++h) {
                    const float *qh = pkt->q[h];
                    float mh = parts[h].m;
                    float lh = parts[h].l;
                    for (uint32_t d = 0u; d < 256u; ++d) {
                        q_ldm[d] = qh[d];
                        o_ldm[d] = (lh == 0.0f) ? 0.0f : parts[h].o[d];
                    }
                    qsa_head_add_bfp8_blk4(mh, lh, o_ldm, q_ldm, raw_kv, bfp8_lut);
                    parts[h].m = mh;
                    parts[h].l = lh;
                    for (uint32_t d = 0u; d < 256u; ++d) {
                        parts[h].o[d] = o_ldm[d];
                    }
                }
            }
        }
        if (g_cfg.worker_idx == 0u && pkt->tail_count > 0u) {
            for (uint32_t h = 0u; h < TT_Q38_QSA_Q_HEADS; ++h) {
                const float *qh = pkt->q[h];
                float mh = parts[h].m;
                float lh = parts[h].l;
                for (uint32_t d = 0u; d < 256u; ++d) {
                    q_ldm[d] = qh[d];
                    o_ldm[d] = (lh == 0.0f) ? 0.0f : parts[h].o[d];
                }
                qsa_head_add_toks(mh, lh, o_ldm, q_ldm, &pkt->tail_k[0][0], &pkt->tail_v[0][0], pkt->tail_count);
                parts[h].m = mh;
                parts[h].l = lh;
                for (uint32_t d = 0u; d < 256u; ++d) {
                    parts[h].o[d] = o_ldm[d];
                }
            }
        }
    }
}

} // namespace q38fw
