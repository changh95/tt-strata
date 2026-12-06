// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Parallel 120-worker TP4 GDN Linear Attention (4 QK / 12 V heads / hd=128) with FP32 expm1 decay.
// P3 Wave 1: compact R=1 packet (7.2 KB), LDM-cached Q/K + 4-way col unroll, 96-slice parallel output norm+sigmoid!
#pragma once

#include "qwen38_brisc_gdn_sfpu.h"
#include "qwen38_brisc_gr_ple.h"

namespace q38fw {

struct GdnRowPkt {
    float q_norm[TT_Q38_GDN_QK_HEADS][TT_Q38_GDN_HEAD_DIM];   // 2048 B
    float k_norm[TT_Q38_GDN_QK_HEADS][TT_Q38_GDN_HEAD_DIM];   // 2048 B
    uint16_t v_bf16[TT_Q38_GDN_V_HEADS][TT_Q38_GDN_HEAD_DIM]; // 3072 B
    float alpha_m1[TT_Q38_GDN_V_HEADS];                       // 48 B
    float beta[TT_Q38_GDN_V_HEADS];                           // 48 B
    uint32_t pad[8];                                          // 32 B -> 7296 B (64B aligned)
};
static_assert(sizeof(GdnRowPkt) == 7296u);
static_assert(TT_Q38_MAX_ROWS * sizeof(GdnRowPkt) <= 0x16000u); // 58 KB <= 88 KB SCRATCH_KV_BUF

[[gnu::noinline]] static void run_gdn_core(const Qwen38LayerDesc &ld, uint32_t rows) {
    const uint32_t t_g0 = wall_clock();
    const uint32_t dnoc = noc_base(g_cfg.dram_noc);
    const uint32_t sub_cnt = g_cfg.num_workers / TT_Q38_DRAM_CHANNELS;
    const uint32_t rp = row_pitch(rows);
    const uint32_t eb = bf16_strip_bytes(rows);
    const uint32_t fb = f32_strip_bytes(rows);

    // 1. Supports fused 258-strip qkv(160)+z(96)+ab(2) (1 matmul, 1 gather+mcast!) OR unfused m0/m1/m2!
    const bool fused_gdn = (ld.m0.total_strips == 258u);
    uint32_t s0_m0 = 0u, s1_m0 = 0u;
    q38_strip_range(ld.m0.total_strips, g_cfg.worker_idx, g_cfg.num_workers, s0_m0, s1_m0);
    const uint32_t conv_cnt = (s0_m0 < 160u) ? ((s1_m0 < 160u ? s1_m0 : 160u) - s0_m0) : 0u;
    const uint32_t max_s = ld.m0.max_strips_per_w;
    const uint32_t cw_bytes = conv_cnt * 128u;
    const uint32_t ch_bytes = conv_cnt * 192u;
    const uint32_t cw_off = g_cfg.dram_sub * max_s * 128u;
    const uint32_t ch_off = g_cfg.dram_sub * max_s * 192u;
    if (conv_cnt > 0u) {
        // Overlap conv_w (& slot-0 conv_hist when !g_batched) with the 258-strip matmul!
        noc_read_chunked_async(dnoc, g_cfg.dram_coord, ld.gdn_conv_w_addr + cw_off, TT_Q38_L1_NORM_W_ADDR, cw_bytes,
                               ID_UNI, 0u);
        if (!g_batched) {
            noc_read_chunked_async(dnoc, g_cfg.dram_coord, ld.aux_state_addr + ch_off, TT_Q38_SCRATCH_STATE, ch_bytes,
                                   ID_UNI, 0u);
        }
    }
    const uint32_t m0_cnt = run_local_mat(ld.m0, TT_Q38_L1_X_ACT_ADDR, TT_Q38_SCRATCH_Y_LOCAL, false, rows);
    if (conv_cnt > 0u) {
        noc_wait_id(dnoc, ID_UNI);
        FENCE();

        const auto *cw = (const uint16_t *)TT_Q38_L1_NORM_W_ADDR;
        auto *hist = (float *)TT_Q38_SCRATCH_STATE;
        auto *qkv = (uint16_t *)TT_Q38_SCRATCH_Y_LOCAL;
        if (g_batched) {
            for (uint32_t r = 0u; r < rows; ++r) {
                const uint32_t h_dram = ld.aux_state_addr + g_batch_slot[r] * ld.idx_slot_stride + ch_off;
                noc_read_sync(dnoc, g_cfg.dram_coord, h_dram, TT_Q38_SCRATCH_STATE, ch_bytes);
                for (uint32_t i = 0u; i < conv_cnt; ++i) {
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        const uint32_t lc = i * 16u + l;
                        const uint16_t *w = cw + lc * 4u;
                        float *hp = hist + lc * 3u;
                        uint16_t &cell = qkv[(i * rp + r) * 16u + l];
                        const float s3 = q38_bf16_to_f32(cell);
                        const float acc = hp[0] * q38_bf16_to_f32(w[0]) + hp[1] * q38_bf16_to_f32(w[1]) +
                                          hp[2] * q38_bf16_to_f32(w[2]) + s3 * q38_bf16_to_f32(w[3]);
                        cell = q38_f32_to_bf16(q38_silu(acc));
                        hp[0] = hp[1];
                        hp[1] = hp[2];
                        hp[2] = s3;
                    }
                }
                noc_write_sync(dnoc, g_cfg.dram_coord, h_dram, TT_Q38_SCRATCH_STATE, ch_bytes);
            }
        } else {
            const bool ckpt_hist = (g_save_ckpt && ld.aux_ckpt_addr != 0u && rows > 1u);
            const uint32_t hist_slot_stride = (sub_cnt * max_s * 192u + 63u) & ~63u;
            for (uint32_t i = 0u; i < conv_cnt; ++i) {
                for (uint32_t l = 0u; l < 16u; ++l) {
                    const uint32_t lc = i * 16u + l;
                    const uint16_t *w = cw + lc * 4u;
                    const float w0 = q38_bf16_to_f32(w[0]);
                    const float w1 = q38_bf16_to_f32(w[1]);
                    const float w2 = q38_bf16_to_f32(w[2]);
                    const float w3 = q38_bf16_to_f32(w[3]);
                    float *hp = hist + lc * 3u;
                    float s0 = hp[0];
                    float s1 = hp[1];
                    float s2 = hp[2];
                    for (uint32_t r = 0u; r < rows; ++r) {
                        uint16_t &cell = qkv[(i * rp + r) * 16u + l];
                        const float s3 = q38_bf16_to_f32(cell);
                        const float acc = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
                        cell = q38_f32_to_bf16(q38_silu(acc));
                        s0 = s1;
                        s1 = s2;
                        s2 = s3;
                        if (ckpt_hist && r + 1u < rows && r < 4u) {
                            auto *ck = (float *)(TT_Q38_SCRATCH_STATE + 16384u + r * ch_bytes) + lc * 3u;
                            ck[0] = s0;
                            ck[1] = s1;
                            ck[2] = s2;
                        }
                    }
                    hp[0] = s0;
                    hp[1] = s1;
                    hp[2] = s2;
                }
            }
            // Async conv_hist write overlaps gather+mcast of qkv+z+ab (chunked defensively, drained before state read!).
            FENCE();
            for (uint32_t off = 0u; off < ch_bytes; off += 16384u) {
                const uint32_t rem = ch_bytes - off;
                noc_write_one_async(dnoc, g_cfg.dram_coord, ld.aux_state_addr + ch_off + off, TT_Q38_SCRATCH_STATE + off,
                                    rem < 16384u ? rem : 16384u, ID_UNI, true, 0u);
            }
            if (ckpt_hist) {
                for (uint32_t r = 0u; r + 1u < rows && r < 4u; ++r) {
                    const uint32_t src_ck = TT_Q38_SCRATCH_STATE + 16384u + r * ch_bytes;
                    const uint32_t dst_ck = ld.aux_ckpt_addr + r * hist_slot_stride + ch_off;
                    for (uint32_t off = 0u; off < ch_bytes; off += 16384u) {
                        const uint32_t rem = ch_bytes - off;
                        noc_write_one_async(dnoc, g_cfg.dram_coord, dst_ck + off, src_ck + off,
                                            rem < 16384u ? rem : 16384u, ID_UNI, true, 0u);
                    }
                }
            }
        }
    }
    (void)m0_cnt;

    if (fused_gdn) {
        if (g_cfg.worker_idx == 0u) {
            noc_read_chunked_async(NOC0_BASE, g_cfg.dram_ch0_coords[0], ld.param0_addr, TT_Q38_L1_NORM_W_ADDR, 384u,
                                   ID_UNI, 0u);
        }
        gather_tiled_to_coord(258u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX, eb);
        if (g_cfg.worker_idx == 0u) {
            noc_wait_id(NOC0_BASE, ID_UNI);
            FENCE();
            mcast_all_workers(TT_Q38_L1_NORM_W_ADDR, 384u);
        }
        sync_chip_release_mcast(TT_Q38_SCRATCH_Y_AUX, 258u * eb);
    } else {
        gather_tiled_to_coord(160u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX, eb);

        // 2. Z gate projection (96 strips, BF16) + AB projection (2 strips, FP32).
        run_local_mat(ld.m1, TT_Q38_L1_X_ACT_ADDR, TT_Q38_SCRATCH_Y_LOCAL, false, rows);
        gather_tiled_to_coord(96u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX + 0xA000u, eb);

        run_local_mat(ld.m2, TT_Q38_L1_X_ACT_ADDR, TT_Q38_SCRATCH_Y_LOCAL, true, rows);
        gather_tiled_to_coord(2u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX + 0x10000u, fb);

        if (g_cfg.worker_idx == 0u) {
            noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ld.param0_addr, TT_Q38_L1_NORM_W_ADDR, 384u);
            mcast_all_workers(TT_Q38_L1_NORM_W_ADDR, 384u);
            mcast_all_workers(TT_Q38_SCRATCH_Y_AUX, 160u * eb);
            mcast_all_workers(TT_Q38_SCRATCH_Y_AUX + 0xA000u, 96u * eb);
        }
        sync_chip_release_mcast(TT_Q38_SCRATCH_Y_AUX + 0x10000u, 2u * fb);
    }
    if (conv_cnt > 0u) {
        noc_wait_id(dnoc, ID_UNI);
    }
    const uint32_t t_g1 = wall_clock();
    if (g_cfg.worker_idx == 0u) {
        g_sub_cyc[1] += t_g1 - t_g0;
    }

    uint32_t vh0 = 0u;
    uint32_t vh1 = 0u;
    q38_strip_range(TT_Q38_GDN_V_HEADS, g_cfg.dram_sub, sub_cnt, vh0, vh1);
    const uint32_t cb = g_cfg.dram_ch;
    const uint32_t vh_cnt = vh1 - vh0;
    const auto *a_log = (const float *)TT_Q38_L1_NORM_W_ADDR;
    const auto *dt_bias = (const float *)(TT_Q38_L1_NORM_W_ADDR + 48u);
    const auto *qkv_t = (const uint16_t *)TT_Q38_SCRATCH_Y_AUX;
    const auto *ab_t_f32 = (const float *)(TT_Q38_SCRATCH_Y_AUX + 0x10000u);
    const auto *ab_t_bf16 = (const uint16_t *)(TT_Q38_SCRATCH_Y_AUX + 256u * eb);

    float q_ldm[TT_Q38_GDN_HEAD_DIM];
    float k_ldm[TT_Q38_GDN_HEAD_DIM];
    if (fused_gdn && vh_cnt > 0u) {
        gdn_sfpu_setup();
        for (uint32_t vi = 0u; vi < vh_cnt; ++vi) {
            const uint32_t vh = vh0 + vi;
            const uint32_t qkh = vh / 3u;
            const uint32_t sl = vh * 8u + cb;
            const uint32_t dram_off = ld.state_addr + vh * 8192u;
            // Overlap 8 KB state DRAM read with L2-norm of Q & K!
            if (!g_batched) {
                noc_read_chunked_async(dnoc, g_cfg.dram_coord, dram_off, TT_Q38_SCRATCH_STATE, 8192u, ID_UNI, 0u);
            }
            auto *out_sl = (float *)(TT_Q38_SCRATCH_Y_LOCAL + vi * 512u);
            auto *kq_l1 = (float *)(TT_Q38_SCRATCH_STATE + 8192u);
            float sq_sl[8] = {};
            for (uint32_t r = 0u; r < rows; ++r) {
                const uint32_t row_dram =
                    g_batched ? (ld.state_addr + g_batch_slot[r] * ld.state_slot_stride + vh * 8192u) : dram_off;
                if (g_batched) {
                    noc_read_chunked_async(dnoc, g_cfg.dram_coord, row_dram, TT_Q38_SCRATCH_STATE, 8192u, ID_UNI, 0u);
                }
                float q_sq = 0.0f;
                float k_sq = 0.0f;
                for (uint32_t d = 0u; d < TT_Q38_GDN_HEAD_DIM; ++d) {
                    const uint32_t qs = qkh * 8u + (d >> 4);
                    const uint32_t ks = 32u + qkh * 8u + (d >> 4);
                    const float qv = q38_bf16_to_f32(qkv_t[(qs * rp + r) * 16u + (d & 15u)]);
                    const float kv = q38_bf16_to_f32(qkv_t[(ks * rp + r) * 16u + (d & 15u)]);
                    q_ldm[d] = qv;
                    k_ldm[d] = kv;
                    q_sq += qv * qv;
                    k_sq += kv * kv;
                }
                const float iq = q38_rsqrtf(q_sq + kRmsEps) * kInvSqrt128;
                const float ik = q38_rsqrtf(k_sq + kRmsEps);
                for (uint32_t d = 0u; d < TT_Q38_GDN_HEAD_DIM; ++d) {
                    kq_l1[d] = k_ldm[d] * ik;
                    kq_l1[128u + d] = q_ldm[d] * iq;
                }
                const float a_val = q38_bf16_to_f32(ab_t_bf16[(0u * rp + r) * 16u + vh]);
                const float b_val = q38_bf16_to_f32(ab_t_bf16[(1u * rp + r) * 16u + vh]);
                const float log_decay = -q38_expf(a_log[vh]) * q38_softplus(a_val + dt_bias[vh]);
                const float am1 = q38_expm1f(log_decay);
                const float beta = q38_sigmoid(b_val);
                if (g_batched || r == 0u) {
                    noc_wait_id(dnoc, ID_UNI);
                    FENCE();
                    gdn_sfpu_unpack_state(TT_Q38_SCRATCH_STATE);
                }
                const uint32_t vs = 64u + vh * 8u + cb;
                const uint16_t *v_row = qkv_t + (vs * rp + r) * 16u;
                sq_sl[r] = gdn_sfpu_step_row(TT_Q38_SCRATCH_STATE, TT_Q38_SCRATCH_STATE + 9216u, am1, beta, v_row,
                                             out_sl + r * 16u);
                if (g_batched) {
                    gdn_sfpu_pack_state(TT_Q38_SCRATCH_STATE);
                    noc_write_sync(dnoc, g_cfg.dram_coord, row_dram, TT_Q38_SCRATCH_STATE, 8192u);
                } else if (g_save_ckpt && ld.state_ckpt_addr != 0u && r + 1u < rows && r < 4u) {
                    const uint32_t ck_l1 = TT_Q38_SCRATCH_STATE + 16384u + r * 8192u;
                    gdn_sfpu_pack_state(ck_l1);
                    // Fire 8 KB checkpoint write asynchronously (overlaps next row r+1 SFPU recurrence!).
                    noc_write_one_async(dnoc, g_cfg.dram_coord,
                                        ld.state_ckpt_addr + (r * TT_Q38_GDN_V_HEADS + vh) * 8192u, ck_l1, 8192u, ID_UNI,
                                        true, 0u);
                }
            }
            if (!g_batched) {
                gdn_sfpu_pack_state(TT_Q38_SCRATCH_STATE);
                // Fire 8 KB state write asynchronously (overlaps my_sq post + sync_chip + gdn_norm!).
                noc_write_one_async(dnoc, g_cfg.dram_coord, dram_off, TT_Q38_SCRATCH_STATE, 8192u, ID_UNI, true, 0u);
            }
            auto *my_sq = (float *)(TT_Q38_L1_REDUCE_ADDR + sl * 32u);
            for (uint32_t r = 0u; r < rows; ++r) {
                my_sq[r] = sq_sl[r];
            }
            if (g_cfg.worker_idx != 0u) {
                noc_write_posted_coord(TT_Q38_L1_REDUCE_ADDR + sl * 32u, TT_Q38_L1_REDUCE_ADDR + sl * 32u, rows * 4u);
            }
            if (vi + 1u < vh_cnt) {
                noc_wait_id(dnoc, ID_UNI);
            }
        }
    } else for (uint32_t vi = 0u; vi < vh_cnt; ++vi) {
        const uint32_t vh = vh0 + vi;
        const uint32_t qkh = vh / 3u;
        const uint32_t sl = vh * 8u + cb;
        const uint32_t dram_off = ld.state_addr + vh * 8192u;
        noc_read_sync(dnoc, g_cfg.dram_coord, dram_off, TT_Q38_SCRATCH_STATE, 8192u);
        auto *state = (float *)TT_Q38_SCRATCH_STATE;
        auto *out_sl = (float *)(TT_Q38_SCRATCH_Y_LOCAL + vi * 512u);

        float sq_sl[8] = {};
        for (uint32_t r = 0u; r < rows; ++r) {
            float q_sq = 0.0f;
            float k_sq = 0.0f;
            for (uint32_t d = 0u; d < TT_Q38_GDN_HEAD_DIM; ++d) {
                const uint32_t qs = qkh * 8u + (d >> 4);
                const uint32_t ks = 32u + qkh * 8u + (d >> 4);
                const float qv = q38_bf16_to_f32(qkv_t[(qs * rp + r) * 16u + (d & 15u)]);
                const float kv = q38_bf16_to_f32(qkv_t[(ks * rp + r) * 16u + (d & 15u)]);
                q_ldm[d] = qv;
                k_ldm[d] = kv;
                q_sq += qv * qv;
                k_sq += kv * kv;
            }
            const float iq = q38_rsqrtf(q_sq + kRmsEps) * kInvSqrt128;
            const float ik = q38_rsqrtf(k_sq + kRmsEps);
            for (uint32_t d = 0u; d < TT_Q38_GDN_HEAD_DIM; ++d) {
                q_ldm[d] = q_ldm[d] * iq;
                k_ldm[d] = k_ldm[d] * ik;
            }
            const float a_val =
                fused_gdn ? q38_bf16_to_f32(ab_t_bf16[(0u * rp + r) * 16u + vh]) : ab_t_f32[(0u * rp + r) * 16u + vh];
            const float b_val =
                fused_gdn ? q38_bf16_to_f32(ab_t_bf16[(1u * rp + r) * 16u + vh]) : ab_t_f32[(1u * rp + r) * 16u + vh];
            const float log_decay = -q38_expf(a_log[vh]) * q38_softplus(a_val + dt_bias[vh]);
            const float am1 = q38_expm1f(log_decay);
            const float beta = q38_sigmoid(b_val);

            const uint32_t vs = 64u + vh * 8u + cb;
            const uint16_t *v_row = qkv_t + (vs * rp + r) * 16u;
            float *o_row = out_sl + r * 16u;

            for (uint32_t col = 0u; col < 16u; col += 4u) {
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                for (uint32_t row = 0u; row < TT_Q38_GDN_HEAD_DIM; ++row) {
                    const float kv = k_ldm[row];
                    float *sr = state + row * 16u + col;
                    const float s0 = __builtin_fmaf(am1, sr[0], sr[0]);
                    const float s1 = __builtin_fmaf(am1, sr[1], sr[1]);
                    const float s2 = __builtin_fmaf(am1, sr[2], sr[2]);
                    const float s3 = __builtin_fmaf(am1, sr[3], sr[3]);
                    sr[0] = s0;
                    sr[1] = s1;
                    sr[2] = s2;
                    sr[3] = s3;
                    p0 = __builtin_fmaf(kv, s0, p0);
                    p1 = __builtin_fmaf(kv, s1, p1);
                    p2 = __builtin_fmaf(kv, s2, p2);
                    p3 = __builtin_fmaf(kv, s3, p3);
                }
                const float d0 = (q38_bf16_to_f32(v_row[col + 0u]) - p0) * beta;
                const float d1 = (q38_bf16_to_f32(v_row[col + 1u]) - p1) * beta;
                const float d2 = (q38_bf16_to_f32(v_row[col + 2u]) - p2) * beta;
                const float d3 = (q38_bf16_to_f32(v_row[col + 3u]) - p3) * beta;
                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                for (uint32_t row = 0u; row < TT_Q38_GDN_HEAD_DIM; ++row) {
                    const float kv = k_ldm[row];
                    const float qv = q_ldm[row];
                    float *sr = state + row * 16u + col;
                    const float s0 = __builtin_fmaf(kv, d0, sr[0]);
                    const float s1 = __builtin_fmaf(kv, d1, sr[1]);
                    const float s2 = __builtin_fmaf(kv, d2, sr[2]);
                    const float s3 = __builtin_fmaf(kv, d3, sr[3]);
                    sr[0] = s0;
                    sr[1] = s1;
                    sr[2] = s2;
                    sr[3] = s3;
                    r0 = __builtin_fmaf(qv, s0, r0);
                    r1 = __builtin_fmaf(qv, s1, r1);
                    r2 = __builtin_fmaf(qv, s2, r2);
                    r3 = __builtin_fmaf(qv, s3, r3);
                }
                o_row[col + 0u] = r0;
                o_row[col + 1u] = r1;
                o_row[col + 2u] = r2;
                o_row[col + 3u] = r3;
                sq_sl[r] += r0 * r0;
                sq_sl[r] += r1 * r1;
                sq_sl[r] += r2 * r2;
                sq_sl[r] += r3 * r3;
            }
        }
        noc_write_sync(dnoc, g_cfg.dram_coord, dram_off, TT_Q38_SCRATCH_STATE, 8192u);
        auto *my_sq = (float *)(TT_Q38_L1_REDUCE_ADDR + sl * 32u);
        for (uint32_t r = 0u; r < rows; ++r) {
            my_sq[r] = sq_sl[r];
        }
        if (g_cfg.worker_idx != 0u) {
            noc_write_posted_coord(TT_Q38_L1_REDUCE_ADDR + sl * 32u, TT_Q38_L1_REDUCE_ADDR + sl * 32u, rows * 4u);
        }
    }
    sync_chip();
    const uint32_t t_g2 = wall_clock();
    if (g_cfg.worker_idx == 0u) {
        g_sub_cyc[2] += t_g2 - t_g1;
    }

    // 5. Coordinator reduces 8 slice sum-of-squares per V head -> 96-slice parallel plain RMSNorm * sigmoid(z)!
    if (g_cfg.worker_idx == 0u) {
        auto *ir_out = (float *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u); // 12 * 8 = 96 floats = 384 B
        for (uint32_t vh = 0u; vh < TT_Q38_GDN_V_HEADS; ++vh) {
            for (uint32_t r = 0u; r < rows; ++r) {
                float sq = 0.0f;
                for (uint32_t cb_i = 0u; cb_i < 8u; ++cb_i) {
                    sq += ((const float *)(TT_Q38_L1_REDUCE_ADDR + (vh * 8u + cb_i) * 32u))[r];
                }
                ir_out[vh * 8u + r] = q38_rsqrtf(sq * (1.0f / float(TT_Q38_GDN_HEAD_DIM)) + kRmsEps);
            }
        }
    }
    sync_chip_release_mcast(TT_Q38_L1_REDUCE_ADDR + 0x3C00u, 384u);

    const auto *ir_all = (const float *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u);
    const auto *norm_w = (const uint16_t *)(TT_Q38_L1_NORM_W_ADDR + 96u);
    const auto *z_t = (const uint16_t *)(TT_Q38_SCRATCH_Y_AUX + (fused_gdn ? (160u * eb) : 0xA000u));
    for (uint32_t vi = 0u; vi < vh_cnt; ++vi) {
        const uint32_t vh = vh0 + vi;
        const uint32_t sl = vh * 8u + cb;
        const auto *out_sl = (const float *)(TT_Q38_SCRATCH_Y_LOCAL + vi * 512u);
        auto *bf_sl = (uint16_t *)(TT_Q38_SCRATCH_STATE + 12288u + vi * eb);
        for (uint32_t r = 0u; r < rp; ++r) {
            uint16_t *op = bf_sl + r * 16u;
            if (r >= rows) {
                for (uint32_t l = 0u; l < 16u; ++l) {
                    op[l] = 0u;
                }
                continue;
            }
            const float ir = ir_all[vh * 8u + r];
            const float *sp = out_sl + r * 16u;
            const uint16_t *zp = z_t + (sl * rp + r) * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) {
                const float normed = sp[l] * ir * q38_bf16_to_f32(norm_w[cb * 16u + l]);
                op[l] = q38_f32_to_bf16(normed * q38_sigmoid(q38_bf16_to_f32(zp[l])));
            }
        }
        if (g_cfg.worker_idx == 0u) {
            auto *dst = (uint16_t *)(TT_Q38_L1_X_ACT_ADDR + sl * eb);
            for (uint32_t i = 0u; i < rp * 16u; ++i) {
                dst[i] = bf_sl[i];
            }
        } else {
            noc_write_posted_coord(TT_Q38_L1_X_ACT_ADDR + sl * eb, TT_Q38_SCRATCH_STATE + 12288u + vi * eb, eb);
        }
    }
    sync_chip_mcast(TT_Q38_L1_X_ACT_ADDR, 96u * eb);
    if (fused_gdn && vh_cnt > 0u) {
        noc_wait_id(dnoc, ID_UNI);
    }
    const uint32_t t_g3 = wall_clock();
    if (g_cfg.worker_idx == 0u) {
        g_sub_cyc[3] += t_g3 - t_g2;
    }

    // 6. Output projection (160 strips, K=1536) -> fused 120w ERISC1 all-reduce (+ optional GR write)!
    run_local_mat(ld.m3, TT_Q38_L1_X_ACT_ADDR, TT_Q38_SCRATCH_Y_LOCAL, true, rows);
    if (g_cfg.worker_idx == 0u) {
        g_sub_cyc[4] += wall_clock() - t_g3;
    }
}

static inline void run_gdn_test(const Qwen38LayerDesc &ld, uint32_t rows) {
    run_gdn_core(ld, rows);
    allreduce_vec_tiled(160u, rows, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_L1_X_ACT_ADDR, true);
}

static inline void run_gdn_layer(const Qwen38LayerDesc &ld, uint32_t rows) {
    float inj[8] = {};
    run_gr_read(ld.attn_gr, rows, inj);
    run_gdn_core(ld, rows);
    allreduce_and_gr_write(rows, TT_Q38_SCRATCH_Y_LOCAL, inj, true);
}

} // namespace q38fw
