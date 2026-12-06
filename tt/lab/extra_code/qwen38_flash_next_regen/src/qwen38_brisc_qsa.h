// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Parallel 120-worker TP4 QSA Sparse Attention + Indexer kernel (P3 Wave 2B):
// - 11-worker parallel Q/K/Idx norm + RoPE (LDM-accelerated)
// - Parallel (blk, head) split at short ctx (<=48 blks -> all 120 cores busy!) & 1-read-per-blk at long ctx
// - 6-head parallel LDM online-softmax reduction (eliminates 2.13 ms core-0 bottleneck -> ~0.08 ms!)
#pragma once

#include "qwen38_brisc_qsa_fpu.h"
#include "qwen38_brisc_qsa_helpers.h"

namespace q38fw {

[[gnu::noinline]] static uint32_t run_qsa_core(const Qwen38LayerDesc &ld, const Qwen38GlobalDesc &gd, uint32_t pos,
                                               uint32_t rows, bool use_bfp4) {
    const uint32_t t_q0 = wall_clock();
    const uint32_t dnoc = noc_base(g_cfg.dram_noc);
    const uint32_t sub_cnt = g_cfg.num_workers / TT_Q38_DRAM_CHANNELS;
    const uint32_t rp = row_pitch(rows);
    const uint32_t eb = bf16_strip_bytes(rows);
    const uint32_t blk_bytes = use_bfp4 ? TT_Q38_KV_BFP4_BLK_BYTES : TT_Q38_KV_BFP8_BLK_BYTES;
    const uint32_t half_bytes = use_bfp4 ? TT_Q38_KV_BFP4_HALF_BYTES : TT_Q38_KV_BFP8_HALF_BYTES;

    // 1. Supports fused 264-strip q(96)+gate(96)+kv(32)+idx_qk(40) (1 matmul, 1 gather+mcast!) OR unfused m0/m1/m2/m4!
    const bool fused_qsa = (ld.m0.total_strips == 264u);
    const uint32_t gate_off = fused_qsa ? (96u * eb) : 0x6000u;
    const uint32_t kv_off = fused_qsa ? (192u * eb) : 0xC000u;
    const uint32_t iqk_off = fused_qsa ? (224u * eb) : 0xE000u;
    if (fused_qsa) {
        if (g_cfg.worker_idx == 0u) {
            // Overlap param0 (1536 B) + row-0 RoPE (256 B) + 10 KB QsaTailState DRAM reads with 264-strip qsa_mats!
            const uint32_t pos0 = g_batched ? g_batch_pos[0] : pos;
            const uint32_t aux0 = ld.aux_state_addr + (g_batched ? g_batch_slot[0] * sizeof(QsaTailState) : 0u);
            noc_read_chunked_async(NOC0_BASE, g_cfg.dram_ch0_coords[0], ld.param0_addr, TT_Q38_L1_NORM_W_ADDR, 1536u,
                                   ID_UNI, 0u);
            noc_read_chunked_async(NOC0_BASE, g_cfg.dram_ch0_coords[0], gd.rope_addr + pos0 * 256u,
                                   TT_Q38_L1_NORM_W_ADDR + 0x600u, 256u, ID_UNI, 0u);
            noc_read_chunked_async(NOC0_BASE, g_cfg.dram_ch0_coords[0], aux0, TT_Q38_SCRATCH_STATE,
                                   sizeof(QsaTailState), ID_UNI, 0u);
        }
        run_local_mat(ld.m0, TT_Q38_L1_X_ACT_ADDR, TT_Q38_SCRATCH_Y_LOCAL, false, rows);
        gather_tiled_to_coord(264u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX, eb);
        if (g_cfg.worker_idx == 0u) {
            noc_wait_id(NOC0_BASE, ID_UNI);
            FENCE();
            mcast_all_workers(TT_Q38_L1_NORM_W_ADDR, 1792u); // param0 (1536 B) + row-0 RoPE (256 B) in 1 mcast!
            if (rows > 1u) {
                auto *ao = (uint16_t *)(TT_Q38_SCRATCH_Y_AUX + 0x10800u);
                for (uint32_t i = 0u; i < 96u * rp * 16u; ++i) {
                    ao[i] = 0u;
                }
            }
        }
        sync_chip_release_mcast(TT_Q38_SCRATCH_Y_AUX, 264u * eb);
    } else {
        run_local_mat(ld.m0, TT_Q38_L1_X_ACT_ADDR, TT_Q38_SCRATCH_Y_LOCAL, false, rows);
        gather_tiled_to_coord(96u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX, eb);

        run_local_mat(ld.m1, TT_Q38_L1_X_ACT_ADDR, TT_Q38_SCRATCH_Y_LOCAL, false, rows);
        gather_tiled_to_coord(96u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX + 0x6000u, eb);

        run_local_mat(ld.m2, TT_Q38_L1_X_ACT_ADDR, TT_Q38_SCRATCH_Y_LOCAL, false, rows);
        gather_tiled_to_coord(32u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX + 0xC000u, eb);

        run_local_mat(ld.m4, TT_Q38_L1_X_ACT_ADDR, TT_Q38_SCRATCH_Y_LOCAL, false, rows);
        gather_tiled_to_coord(40u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX + 0xE000u, eb);

        if (g_cfg.worker_idx == 0u) {
            noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ld.param0_addr, TT_Q38_L1_NORM_W_ADDR, 1536u);
            mcast_all_workers(TT_Q38_L1_NORM_W_ADDR, 1536u);
            mcast_all_workers(TT_Q38_SCRATCH_Y_AUX, 96u * eb);
            mcast_all_workers(TT_Q38_SCRATCH_Y_AUX + 0x6000u, 96u * eb);
            mcast_all_workers(TT_Q38_SCRATCH_Y_AUX + 0xC000u, 32u * eb);
            auto *ao = (uint16_t *)(TT_Q38_SCRATCH_Y_AUX + 0x10800u);
            for (uint32_t i = 0u; i < 96u * rp * 16u; ++i) {
                ao[i] = 0u;
            }
        }
        sync_chip_release_mcast(TT_Q38_SCRATCH_Y_AUX + 0xE000u, 40u * eb);
    }
    const uint32_t t_q1 = wall_clock();
    if (g_cfg.worker_idx == 0u) {
        g_sub_cyc[5] += t_q1 - t_q0;
    }

    uint32_t last_selected = 0u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t t_qp0 = wall_clock();
        const uint32_t tok_pos = g_batched ? g_batch_pos[r] : (pos + r);
        const uint32_t bs = g_batched ? g_batch_slot[r] : 0u;
        const uint32_t aux_r = ld.aux_state_addr + bs * sizeof(QsaTailState);
        const uint32_t kv_r = ld.state_addr + bs * ld.state_slot_stride;
        const uint32_t idx_r = ((ld.idx_k_blocks_addr & ~63u) + bs * ld.idx_slot_stride) | (ld.idx_k_blocks_addr & 1u);
        const uint32_t num_complete = (tok_pos + 1u) / TT_Q38_KV_BLOCK_TOKS;
        const uint32_t tail_cnt = (tok_pos + 1u) % TT_Q38_KV_BLOCK_TOKS;
        const uint32_t slot = tok_pos & 3u;

        // 2. Parallel Q/K/Idx norm + RoPE across workers!
        // When fused_qsa && r==0, param0 + RoPE(pos0) + aux0 were ALREADY loaded & mcasted during qsa_mats!
        if (!(fused_qsa && r == 0u)) {
            if (g_cfg.worker_idx == 0u) {
                noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], gd.rope_addr + tok_pos * 256u,
                              TT_Q38_L1_NORM_W_ADDR + 0x600u, 256u);
                mcast_all_workers(TT_Q38_L1_NORM_W_ADDR + 0x600u, 256u);
                noc_read_chunked_async(NOC0_BASE, g_cfg.dram_ch0_coords[0], aux_r, TT_Q38_SCRATCH_STATE,
                                       sizeof(QsaTailState), ID_UNI, 0u);
            }
            sync_chip();
        }

        const auto *qn_w = (const uint16_t *)(TT_Q38_L1_NORM_W_ADDR + 0u);
        const auto *kn_w = (const uint16_t *)(TT_Q38_L1_NORM_W_ADDR + 512u);
        const auto *iqn_w = (const uint16_t *)(TT_Q38_L1_NORM_W_ADDR + 1024u);
        const auto *ikn_w = (const uint16_t *)(TT_Q38_L1_NORM_W_ADDR + 1280u);
        const auto *rope_cur = (const float *)(TT_Q38_L1_NORM_W_ADDR + 0x600u);
        const auto *q_t = (const uint16_t *)(TT_Q38_SCRATCH_Y_AUX + 0x0000u);
        const auto *kv_t = (const uint16_t *)(TT_Q38_SCRATCH_Y_AUX + kv_off);
        const auto *iqk_t = (const uint16_t *)(TT_Q38_SCRATCH_Y_AUX + iqk_off);

        // Assign 11 norm+RoPE jobs (0..5: Q heads, 6..9: idx_q heads, 10: K head) across workers!
        uint32_t job_iter = 0u;
        for (uint32_t job = g_cfg.worker_idx; job < 11u; job += g_cfg.num_workers, ++job_iter) {
            const uint32_t buf_addr = TT_Q38_SCRATCH_Y_LOCAL + job_iter * 2560u;
            auto *buf = (float *)buf_addr;
            if (job < 6u) {
                const uint32_t h = job;
                for (uint32_t d = 0u; d < TT_Q38_QSA_HEAD_DIM; ++d) {
                    const uint32_t s = h * 16u + (d >> 4);
                    buf[d] = q38_bf16_to_f32(q_t[(s * rp + r) * 16u + (d & 15u)]);
                }
                qsa_norm_rope_vec(buf, qn_w, TT_Q38_QSA_HEAD_DIM, rope_cur);
                const uint32_t dst = TT_Q38_SCRATCH_KV_BUF + uint32_t(offsetof(QsaAttnPkt, q)) + h * 1024u;
                if (g_cfg.worker_idx == 0u) {
                    auto *dp = (float *)dst;
                    for (uint32_t d = 0u; d < 256u; ++d) {
                        dp[d] = buf[d];
                    }
                } else {
                    noc_write_posted_coord(dst, buf_addr, 1024u);
                }
            } else if (job < 10u) {
                const uint32_t h = job - 6u;
                for (uint32_t d = 0u; d < TT_Q38_IDX_HEAD_DIM; ++d) {
                    const uint32_t s = h * 8u + (d >> 4);
                    buf[d] = q38_bf16_to_f32(iqk_t[(s * rp + r) * 16u + (d & 15u)]);
                }
                qsa_norm_rope_vec(buf, iqn_w, TT_Q38_IDX_HEAD_DIM, rope_cur);
                const uint32_t dst = TT_Q38_L1_NORM_W_ADDR + 0x800u + h * 512u;
                if (g_cfg.worker_idx == 0u) {
                    auto *dp = (float *)dst;
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        dp[d] = buf[d];
                    }
                } else {
                    noc_write_posted_coord(dst, buf_addr, 512u);
                }
            } else {
                for (uint32_t d = 0u; d < TT_Q38_QSA_HEAD_DIM; ++d) {
                    const uint32_t ks = d >> 4;
                    const uint32_t vs = 16u + (d >> 4);
                    buf[d] = q38_bf16_to_f32(kv_t[(ks * rp + r) * 16u + (d & 15u)]);
                    buf[256u + d] = q38_bf16_to_f32(kv_t[(vs * rp + r) * 16u + (d & 15u)]);
                }
                qsa_norm_rope_vec(buf, kn_w, TT_Q38_QSA_HEAD_DIM, rope_cur);
                for (uint32_t d = 0u; d < TT_Q38_IDX_HEAD_DIM; ++d) {
                    const uint32_t s = 32u + (d >> 4);
                    buf[512u + d] = q38_bf16_to_f32(iqk_t[(s * rp + r) * 16u + (d & 15u)]);
                }
                // Write new token's K/V/idx_k to SCRATCH_STATE + sizeof(QsaTailState) so it never races with w0's
                // async aux_state_addr DRAM read into SCRATCH_STATE!
                const uint32_t dst_k = TT_Q38_SCRATCH_STATE + sizeof(QsaTailState);
                if (g_cfg.worker_idx == 0u) {
                    auto *dk = (float *)dst_k;
                    for (uint32_t d = 0u; d < 640u; ++d) {
                        dk[d] = buf[d];
                    }
                } else {
                    noc_write_posted_coord(dst_k, buf_addr, 640u * 4u);
                }
            }
        }
        sync_chip();

        if (g_cfg.worker_idx == 0u) {
            noc_wait_id(NOC0_BASE, ID_UNI);
            FENCE();
            auto *tail = (QsaTailState *)TT_Q38_SCRATCH_STATE;
            const auto *new_kv = (const float *)(TT_Q38_SCRATCH_STATE + sizeof(QsaTailState));
            for (uint32_t d = 0u; d < 256u; ++d) {
                tail->k[slot][d] = new_kv[d];
                tail->v[slot][d] = new_kv[256u + d];
            }
            for (uint32_t d = 0u; d < 128u; ++d) {
                tail->idx_k[slot][d] = new_kv[512u + d];
            }
            auto *pkt = (QsaAttnPkt *)TT_Q38_SCRATCH_KV_BUF;
            // Write ONLY the 3 modified slot slices (2560 B vs 10240 B = 4x less DRAM ch0 write traffic!).
            FENCE();
            noc_write_one_async(NOC0_BASE, g_cfg.dram_ch0_coords[0], aux_r + slot * 1024u,
                                TT_Q38_SCRATCH_STATE + slot * 1024u, 1024u, ID_UNI, true, 0u);
            noc_write_one_async(NOC0_BASE, g_cfg.dram_ch0_coords[0], aux_r + 4096u + slot * 1024u,
                                TT_Q38_SCRATCH_STATE + 4096u + slot * 1024u, 1024u, ID_UNI, true, 0u);
            noc_write_one_async(NOC0_BASE, g_cfg.dram_ch0_coords[0], aux_r + 8192u + slot * 512u,
                                TT_Q38_SCRATCH_STATE + 8192u + slot * 512u, 512u, ID_UNI, true, 0u);
            noc_wait_id(NOC0_BASE, ID_UNI);
            if (g_save_ckpt && ld.aux_ckpt_addr != 0u && r + 1u < rows && r < 4u) {
                noc_write_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ld.aux_ckpt_addr + r * sizeof(QsaTailState),
                               TT_Q38_SCRATCH_STATE, sizeof(QsaTailState));
            }

            if (slot == 3u) {
                const uint32_t blk = tok_pos >> 2;
                const uint32_t bch = blk & 7u;
                const uint32_t boff = (blk >> 3) * blk_bytes;
                auto *kv_pkg = (uint8_t *)(TT_Q38_SCRATCH_STATE + sizeof(QsaTailState));
                if (use_bfp4) {
                    q38_pack_kv4_bfp4_half(&tail->k[0][0], kv_pkg);
                    q38_pack_kv4_bfp4_half(&tail->v[0][0], kv_pkg + half_bytes);
                } else {
                    q38_pack_kv4_bfp8_half(&tail->k[0][0], kv_pkg);
                    q38_pack_kv4_bfp8_half(&tail->v[0][0], kv_pkg + half_bytes);
                }
                noc_write_sync(NOC0_BASE, g_cfg.dram_ch0_coords[bch], kv_r + boff,
                               TT_Q38_SCRATCH_STATE + sizeof(QsaTailState), blk_bytes);

                float pooled[TT_Q38_IDX_HEAD_DIM];
                for (uint32_t d = 0u; d < TT_Q38_IDX_HEAD_DIM; ++d) {
                    pooled[d] = 0.25f * (tail->idx_k[0][d] + tail->idx_k[1][d] + tail->idx_k[2][d] + tail->idx_k[3][d]);
                }
                noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], gd.rope_addr + (blk * 4u) * 256u,
                              TT_Q38_L1_NORM_W_ADDR + 0x700u, 256u);
                qsa_norm_rope_vec(pooled, ikn_w, TT_Q38_IDX_HEAD_DIM, (const float *)(TT_Q38_L1_NORM_W_ADDR + 0x700u));
                const uint32_t ik_pkg_l1 = TT_Q38_SCRATCH_STATE + sizeof(QsaTailState) + 0x1000u;
                auto *ik_pkg = (uint16_t *)ik_pkg_l1;
                for (uint32_t d = 0u; d < TT_Q38_IDX_HEAD_DIM; ++d) {
                    ik_pkg[d] = q38_f32_to_bf16(pooled[d]);
                }
                if (idx_r & 1u) {
                    // 64B-aligned DRAM write for 16-block BF16 strip (reads/merges 2-row 64B pair on odd rows!).
                    const uint32_t lb = blk >> 3;
                    const uint32_t g = lb >> 4;
                    const uint32_t row = lb & 15u;
                    const uint32_t pair_off = (row & ~1u) * 32u;
                    const uint32_t gbase = (idx_r & ~63u) + g * 4096u;
                    const uint32_t pair_l1 = ik_pkg_l1 + 256u;
                    for (uint32_t kt = 0u; kt < 8u; ++kt) {
                        const uint32_t dram_a = gbase + kt * 512u + pair_off;
                        auto *p64 = (uint32_t *)(pair_l1 + kt * 64u);
                        if (row & 1u) {
                            noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[bch], dram_a, pair_l1 + kt * 64u, 64u);
                        } else {
                            for (uint32_t w = 8u; w < 16u; ++w) {
                                p64[w] = 0u;
                            }
                        }
                        const auto *src_w = (const uint32_t *)(ik_pkg_l1 + kt * 32u);
                        const uint32_t woff = (row & 1u) ? 8u : 0u;
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            p64[woff + w] = src_w[w];
                        }
                    }
                    FENCE();
                    for (uint32_t kt = 0u; kt < 8u; ++kt) {
                        noc_write_one_async(NOC0_BASE, g_cfg.dram_ch0_coords[bch], gbase + kt * 512u + pair_off,
                                            pair_l1 + kt * 64u, 64u, ID_UNI, true, 0u);
                    }
                    noc_wait_id(NOC0_BASE, ID_UNI);
                } else {
                    noc_write_sync(NOC0_BASE, g_cfg.dram_ch0_coords[bch], idx_r + (blk >> 3) * 256u, ik_pkg_l1, 256u);
                }
            }

            pkt->tail_count = tail_cnt;
            pkt->use_bfp4 = use_bfp4 ? 1u : 0u;
            for (uint32_t t = 0u; t < tail_cnt; ++t) {
                for (uint32_t d = 0u; d < TT_Q38_QSA_HEAD_DIM; ++d) {
                    pkt->tail_k[t][d] = tail->k[t][d];
                    pkt->tail_v[t][d] = tail->v[t][d];
                }
            }
            if (num_complete <= TT_Q38_IDX_TOP_BLOCKS) {
                pkt->selected_count = num_complete;
                for (uint32_t b = 0u; b < num_complete; ++b) {
                    pkt->selected_blocks[b] = b;
                }
            } else if (ld.idx_k_blocks_addr & 1u) {
                // Pack idx_q[4][128] FP32 into 8-row tiled BF16 (8 strips x 256 B = 2048 B) for FPU 16-blk indexer!
                const auto *iq_f = (const float *)(TT_Q38_L1_NORM_W_ADDR + 0x800u);
                auto *iq_t = (uint16_t *)(TT_Q38_L1_NORM_W_ADDR + 0x1000u);
                for (uint32_t kt = 0u; kt < 8u; ++kt) {
                    for (uint32_t r8 = 0u; r8 < 8u; ++r8) {
                        uint16_t *dp = iq_t + (kt * 8u + r8) * 16u;
                        if (r8 < TT_Q38_IDX_Q_HEADS) {
                            const float *sp = iq_f + r8 * TT_Q38_IDX_HEAD_DIM + kt * 16u;
                            for (uint32_t l = 0u; l < 16u; ++l) {
                                dp[l] = q38_f32_to_bf16(sp[l]);
                            }
                        } else {
                            for (uint32_t l = 0u; l < 16u; ++l) {
                                dp[l] = 0u;
                            }
                        }
                    }
                }
                mcast_all_workers(TT_Q38_L1_NORM_W_ADDR + 0x1000u, 2048u);
            } else {
                mcast_all_workers(TT_Q38_L1_NORM_W_ADDR + 0x800u, 2048u);
            }
        }
        sync_chip();

        // 3. Sparse indexer top-512 block selection when num_complete > 512.
        if (num_complete > TT_Q38_IDX_TOP_BLOCKS) {
            if (idx_r & 1u) {
                const uint32_t ch_stride = qsa_run_fpu_indexer(idx_r, num_complete, sub_cnt);
                if (g_cfg.worker_idx == 0u) {
                    qsa_merge_glob_heap_ldm(TT_Q38_SCRATCH_Y_LOCAL, ch_stride, (QsaAttnPkt *)TT_Q38_SCRATCH_KV_BUF);
                }
            } else {
                const uint32_t ch = g_cfg.dram_ch;
                const uint32_t ch_blks = (num_complete > ch) ? ((num_complete - 1u - ch) / 8u + 1u) : 0u;
                auto *loc_heap = (QsaIdxCand *)(TT_Q38_SCRATCH_KV_BUF + 0x4000u);
                uint32_t loc_sz = 0u;
                uint32_t b0 = 0u, b1 = 0u;
                q38_strip_range(ch_blks, g_cfg.dram_sub, sub_cnt, b0, b1);
                const auto *idx_q = (const float *)(TT_Q38_L1_NORM_W_ADDR + 0x800u);
                auto *k_chunk = (uint16_t *)(TT_Q38_SCRATCH_KV_BUF + 0x6000u);
                for (uint32_t lb = b0; lb < b1; lb += 64u) {
                    const uint32_t cnt = ((b1 - lb) < 64u) ? (b1 - lb) : 64u;
                    noc_read_sync(dnoc, g_cfg.dram_coord, ld.idx_k_blocks_addr + lb * 256u,
                                  TT_Q38_SCRATCH_KV_BUF + 0x6000u, cnt * 256u);
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        const uint16_t *kb = k_chunk + j * TT_Q38_IDX_HEAD_DIM;
                        float total = 0.0f;
                        for (uint32_t h = 0u; h < TT_Q38_IDX_Q_HEADS; ++h) {
                            const float *qh = idx_q + h * TT_Q38_IDX_HEAD_DIM;
                            float dot = 0.0f;
                            for (uint32_t d = 0u; d < TT_Q38_IDX_HEAD_DIM; ++d) {
                                dot += qh[d] * q38_bf16_to_f32(kb[d]);
                            }
                            if (dot > 0.0f) {
                                total += dot;
                            }
                        }
                        qsa_heap_push(loc_heap, loc_sz, TT_Q38_IDX_TOP_BLOCKS, total * kInvSqrt128, (lb + j) * 8u + ch);
                    }
                }
                QsaIdxCand *glob_heap = (QsaIdxCand *)(TT_Q38_SCRATCH_STATE + 0x8000u);
                uint32_t glob_sz = 0u;
                for (uint32_t wbase = 0u; wbase < g_cfg.num_workers; wbase += 24u) {
                    const uint32_t wend = (wbase + 24u < g_cfg.num_workers) ? (wbase + 24u) : g_cfg.num_workers;
                    if (g_cfg.worker_idx >= wbase && g_cfg.worker_idx < wend) {
                        const uint32_t wslot = g_cfg.worker_idx - wbase;
                        const uint32_t slot_addr = TT_Q38_SCRATCH_Y_LOCAL + wslot * 4160u;
                        auto *hdr = (uint32_t *)(TT_Q38_SCRATCH_KV_BUF + 0x3FC0u);
                        hdr[0] = loc_sz;
                        if (g_cfg.worker_idx == 0u) {
                            *(uint32_t *)slot_addr = loc_sz;
                            auto *dst = (QsaIdxCand *)(slot_addr + 16u);
                            for (uint32_t i = 0u; i < loc_sz; ++i) {
                                dst[i] = loc_heap[i];
                            }
                        } else {
                            noc_write_sync(gather_noc(), g_cfg.coord_noc, slot_addr, TT_Q38_SCRATCH_KV_BUF + 0x3FC0u,
                                           16u);
                            if (loc_sz > 0u) {
                                noc_write_sync(gather_noc(), g_cfg.coord_noc, slot_addr + 16u,
                                               TT_Q38_SCRATCH_KV_BUF + 0x4000u, loc_sz * sizeof(QsaIdxCand));
                            }
                        }
                    }
                    sync_chip();
                    if (g_cfg.worker_idx == 0u) {
                        for (uint32_t wslot = 0u; wslot < (wend - wbase); ++wslot) {
                            const uint32_t slot_addr = TT_Q38_SCRATCH_Y_LOCAL + wslot * 4160u;
                            const uint32_t cnt = *(const uint32_t *)slot_addr;
                            const auto *cands = (const QsaIdxCand *)(slot_addr + 16u);
                            for (uint32_t i = 0u; i < cnt; ++i) {
                                qsa_heap_push(glob_heap, glob_sz, TT_Q38_IDX_TOP_BLOCKS, cands[i].score, cands[i].blk);
                            }
                        }
                    }
                    sync_chip();
                }
                if (g_cfg.worker_idx == 0u) {
                    auto *pkt = (QsaAttnPkt *)TT_Q38_SCRATCH_KV_BUF;
                    pkt->selected_count = glob_sz;
                    for (uint32_t i = 0u; i < glob_sz; ++i) {
                        pkt->selected_blocks[i] = glob_heap[i].blk;
                    }
                    for (uint32_t i = 1u; i < glob_sz; ++i) {
                        const uint32_t v = pkt->selected_blocks[i];
                        uint32_t j = i;
                        while (j > 0u && pkt->selected_blocks[j - 1u] > v) {
                            pkt->selected_blocks[j] = pkt->selected_blocks[j - 1u];
                            --j;
                        }
                        pkt->selected_blocks[j] = v;
                    }
                }
            }
        }

        // 4. Broadcast compact QsaAttnPkt -> DRAM-local flash attention -> 48w (row1) or 6w parallel reduction!
        uint32_t pkt_bytes = sizeof(QsaAttnPkt);
        if (g_cfg.worker_idx == 0u) {
            const auto *p0 = (const QsaAttnPkt *)TT_Q38_SCRATCH_KV_BUF;
            last_selected = p0->selected_count;
            pkt_bytes = (uint32_t(offsetof(QsaAttnPkt, selected_blocks)) + ((p0->selected_count + 15u) & ~15u) * 4u);
        }
        sync_chip_release_mcast(TT_Q38_SCRATCH_KV_BUF, pkt_bytes);
        const uint32_t t_qa0 = wall_clock();
        if (g_cfg.worker_idx == 0u) {
            g_sub_cyc[6] += t_qa0 - t_qp0;
        }

        const auto *pkt = (const QsaAttnPkt *)TT_Q38_SCRATCH_KV_BUF;
        auto *parts = (QsaHeadPartial *)TT_Q38_SCRATCH_STATE; // 6 x 1040 B = 6240 B
        for (uint32_t h = 0u; h < TT_Q38_QSA_Q_HEADS; ++h) {
            parts[h].m = -1e30f;
            parts[h].l = 0.0f;
        }

        // Short-ctx (<=48 blks & 120w): split (blk, head) across all 120 workers (6x faster!).
        // Long-ctx (>48 blks or 8w): split by blk so each KV block is read ONCE from GDDR6!
        const bool head_split = (g_cfg.num_workers >= 48u && pkt->selected_count <= 48u);
        const bool slice96_red = (g_cfg.num_workers >= 96u);
        // Pre-zero reducer l slots BEFORE sync so only non-empty workers need to send in qsa_red!
        if (slice96_red) {
            if (g_cfg.worker_idx < 96u) {
                for (uint32_t w = 0u; w < g_cfg.num_workers; ++w) {
                    ((QsaSlicePartial *)(TT_Q38_SCRATCH_Y_LOCAL + w * sizeof(QsaSlicePartial)))->l = 0.0f;
                }
            }
        } else if (g_cfg.worker_idx < TT_Q38_QSA_Q_HEADS) {
            for (uint32_t w = 0u; w < g_cfg.num_workers; ++w) {
                ((QsaHeadPartial *)(TT_Q38_SCRATCH_Y_LOCAL + w * sizeof(QsaHeadPartial)))->l = 0.0f;
            }
        }
        qsa_run_attn_workers(kv_r, sub_cnt, use_bfp4, fused_qsa, head_split, blk_bytes, half_bytes);
        sync_chip();
        const uint32_t t_qr0 = wall_clock();
        if (g_cfg.worker_idx == 0u) {
            g_sub_cyc[7] += t_qr0 - t_qa0;
        }

        if (slice96_red) {
            // 5A. 96-Worker Parallel Slice Reduction (6 heads x 16 slices of 16 dims = 1 strip/worker) + Fused gate!
            const uint32_t dst_slot = TT_Q38_SCRATCH_Y_LOCAL + g_cfg.worker_idx * sizeof(QsaSlicePartial);
            auto *stg_base = (QsaSlicePartial *)(TT_Q38_SCRATCH_STATE + 0x5000u); // 96 x 80 B = 7680 B < 68 KB
            bool sent_any = false;
            for (uint32_t h = 0u; h < TT_Q38_QSA_Q_HEADS; ++h) {
                if (parts[h].l == 0.0f) {
                    continue;
                }
                for (uint32_t q = 0u; q < 16u; ++q) {
                    const uint32_t rw = h * 16u + q;
                    if (g_cfg.worker_idx == rw) {
                        auto *dp = (QsaSlicePartial *)dst_slot;
                        dp->m = parts[h].m;
                        dp->l = parts[h].l;
                        for (uint32_t d = 0u; d < 16u; ++d) {
                            dp->o[d] = parts[h].o[q * 16u + d];
                        }
                    } else {
                        auto *sp = &stg_base[rw];
                        sp->m = parts[h].m;
                        sp->l = parts[h].l;
                        for (uint32_t d = 0u; d < 16u; ++d) {
                            sp->o[d] = parts[h].o[q * 16u + d];
                        }
                        FENCE();
                        noc_write_one_async(gather_noc(), g_cfg.worker_coords[rw], dst_slot,
                                            TT_Q38_SCRATCH_STATE + 0x5000u + rw * sizeof(QsaSlicePartial), 72u, ID_UNI,
                                            true, 0u);
                        sent_any = true;
                    }
                }
            }
            if (sent_any) {
                noc_wait_id(gather_noc(), ID_UNI);
            }
            sync_chip();

            if (g_cfg.worker_idx < 96u) {
                const uint32_t s0 = g_cfg.worker_idx;
                float mh = -1e30f;
                float lh = 0.0f;
                float sl_o[16];
                for (uint32_t d = 0u; d < 16u; ++d) {
                    sl_o[d] = 0.0f;
                }
                for (uint32_t w = 0u; w < g_cfg.num_workers; ++w) {
                    const auto &src = *(const QsaSlicePartial *)(TT_Q38_SCRATCH_Y_LOCAL + w * sizeof(QsaSlicePartial));
                    if (src.l != 0.0f) {
                        qsa_slice_merge_ldm(mh, lh, sl_o, src);
                    }
                }
                const float inv_l = (lh > 0.0f) ? q38_recipf(lh) : 0.0f;
                const auto *gate_t = (const uint16_t *)(TT_Q38_SCRATCH_Y_AUX + gate_off + (s0 * rp + r) * 32u);
                auto *ao_loc = (uint16_t *)TT_Q38_SCRATCH_STATE;
                for (uint32_t d = 0u; d < 16u; ++d) {
                    ao_loc[d] = q38_f32_to_bf16((sl_o[d] * inv_l) * q38_sigmoid(q38_bf16_to_f32(gate_t[d])));
                }
                const uint32_t dst_addr =
                    (rows == 1u) ? (TT_Q38_L1_X_ACT_ADDR + s0 * 32u)
                                 : (TT_Q38_SCRATCH_Y_AUX + 0x10800u + (s0 * rp + r) * 32u);
                if (g_cfg.worker_idx == 0u) {
                    auto *dp = (uint16_t *)dst_addr;
                    for (uint32_t d = 0u; d < 16u; ++d) {
                        dp[d] = ao_loc[d];
                    }
                } else {
                    noc_write_posted_coord(dst_addr, TT_Q38_SCRATCH_STATE, 32u);
                }
            }
            if (rows == 1u) {
                sync_chip_mcast(TT_Q38_L1_X_ACT_ADDR, 96u * 32u);
            } else {
                sync_chip();
            }
            if (g_cfg.worker_idx == 0u) {
                g_sub_cyc[8] += wall_clock() - t_qr0;
            }
            continue;
        }

        // 5B. General 6-Head Parallel LDM Reduction (rows > 1 or < 48 workers):
        for (uint32_t h = 0u; h < TT_Q38_QSA_Q_HEADS; ++h) {
            if (parts[h].l == 0.0f) {
                continue;
            }
            const uint32_t dst_addr = TT_Q38_SCRATCH_Y_LOCAL + g_cfg.worker_idx * sizeof(QsaHeadPartial);
            const uint32_t src_addr = TT_Q38_SCRATCH_STATE + h * sizeof(QsaHeadPartial);
            if (g_cfg.worker_idx == h) {
                auto *dp = (QsaHeadPartial *)dst_addr;
                dp->m = parts[h].m;
                dp->l = parts[h].l;
                for (uint32_t d = 0u; d < 256u; ++d) {
                    dp->o[d] = parts[h].o[d];
                }
            } else {
                noc_write_sync(gather_noc(), g_cfg.worker_coords[h], dst_addr, src_addr, sizeof(QsaHeadPartial));
            }
        }
        sync_chip();

        if (g_cfg.worker_idx < TT_Q38_QSA_Q_HEADS) {
            qsa_reduce_6head_general(g_cfg.worker_idx);
        }
        sync_chip_mcast(TT_Q38_SCRATCH_KV_BUF, TT_Q38_QSA_Q_HEADS * 1024u);
        const uint32_t t_qg0 = wall_clock();
        if (g_cfg.worker_idx == 0u) {
            g_sub_cyc[8] += t_qg0 - t_qr0;
        }

        // 96-worker parallel sigmoid(gate) (16 sigmoids/worker -> ~2 us instead of 40 us on 6 workers!).
        {
            uint32_t as0 = 0u, as1 = 0u;
            q38_strip_range(96u, g_cfg.worker_idx, g_cfg.num_workers, as0, as1);
            const auto *oh_all = (const float *)TT_Q38_SCRATCH_KV_BUF;
            const auto *gate_t = (const uint16_t *)(TT_Q38_SCRATCH_Y_AUX + gate_off);
            auto *ao_loc = (uint16_t *)TT_Q38_SCRATCH_STATE;
            for (uint32_t i = 0u; i < as1 - as0; ++i) {
                const uint32_t s = as0 + i;
                const float *op_f = oh_all + s * 16u;
                const uint16_t *gp = gate_t + (s * rp + r) * 16u;
                uint16_t *op = ao_loc + i * 16u;
                for (uint32_t l = 0u; l < 16u; ++l) {
                    op[l] = q38_f32_to_bf16(op_f[l] * q38_sigmoid(q38_bf16_to_f32(gp[l])));
                }
            }
            if (as1 > as0) {
                if (rows == 1u) {
                    const uint32_t dst_addr = TT_Q38_SCRATCH_Y_AUX + 0x10800u + as0 * 32u;
                    const uint32_t bytes = (as1 - as0) * 32u;
                    if (g_cfg.worker_idx == 0u) {
                        auto *dp = (uint16_t *)dst_addr;
                        for (uint32_t i = 0u; i < bytes / 2u; ++i) {
                            dp[i] = ao_loc[i];
                        }
                    } else {
                        noc_write_posted_coord(dst_addr, TT_Q38_SCRATCH_STATE, bytes);
                    }
                } else {
                    for (uint32_t i = 0u; i < as1 - as0; ++i) {
                        const uint32_t dst_addr = TT_Q38_SCRATCH_Y_AUX + 0x10800u + ((as0 + i) * rp + r) * 32u;
                        if (g_cfg.worker_idx == 0u) {
                            auto *dp = (uint16_t *)dst_addr;
                            for (uint32_t l = 0u; l < 16u; ++l) {
                                dp[l] = ao_loc[i * 16u + l];
                            }
                        } else {
                            noc_write_posted_coord(dst_addr, TT_Q38_SCRATCH_STATE + i * 32u, 32u);
                        }
                    }
                }
            }
        }
        sync_chip();
        if (g_cfg.worker_idx == 0u) {
            g_sub_cyc[9] += wall_clock() - t_qg0;
        }
    }

    // 6. Multicast attention output -> o_proj (160 strips, K=1536)! (Already in X_ACT if slice96_red!)
    if (!(g_cfg.num_workers >= 96u && rows == 1u)) {
        if (g_cfg.worker_idx == 0u) {
            auto *dst = (uint32_t *)TT_Q38_L1_X_ACT_ADDR;
            const auto *src = (const uint32_t *)(TT_Q38_SCRATCH_Y_AUX + 0x10800u);
            for (uint32_t i = 0u; i < (96u * eb) / 4u; ++i) {
                dst[i] = src[i];
            }
            mcast_all_workers(TT_Q38_L1_X_ACT_ADDR, 96u * eb);
        }
        sync_chip();
    }

    run_local_mat(ld.m3, TT_Q38_L1_X_ACT_ADDR, TT_Q38_SCRATCH_Y_LOCAL, true, rows);
    return last_selected;
}

static inline uint32_t run_qsa_test(const Qwen38LayerDesc &ld, const Qwen38GlobalDesc &gd, uint32_t pos, uint32_t rows,
                                    bool use_bfp4) {
    const uint32_t sel = run_qsa_core(ld, gd, pos, rows, use_bfp4);
    allreduce_vec_tiled(160u, rows, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_L1_X_ACT_ADDR, true);
    return sel;
}

static inline uint32_t run_qsa_layer(const Qwen38LayerDesc &ld, const Qwen38GlobalDesc &gd, uint32_t pos, uint32_t rows,
                                     bool use_bfp4) {
    float inj[8] = {};
    run_gr_read(ld.attn_gr, rows, inj);
    const uint32_t sel = run_qsa_core(ld, gd, pos, rows, use_bfp4);
    allreduce_and_gr_write(rows, TT_Q38_SCRATCH_Y_LOCAL, inj, true);
    return sel;
}

} // namespace q38fw
