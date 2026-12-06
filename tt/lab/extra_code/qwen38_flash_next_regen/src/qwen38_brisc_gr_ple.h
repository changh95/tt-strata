// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Parallel 120-worker all-reduce, zero-centered RMSNorm, Gated Residual (GR), and PLE kernels.
// Uses compact flat [strips*16] layout when rows==1 (8x less L1/NoC traffic!) and [strips][8x16] when rows>1.
#pragma once

#include "qwen38_brisc_mvmul.h"
#include "qwen38_brisc_sfpu_ops.h"

namespace q38fw {

static inline uint32_t row_pitch(uint32_t rows) {
    return (rows == 1u) ? 1u : 8u;
}

static inline uint32_t bf16_strip_bytes(uint32_t rows) {
    return (rows == 1u) ? 32u : 256u;
}

static inline uint32_t f32_strip_bytes(uint32_t rows) {
    return (rows == 1u) ? 64u : 512u;
}

// Fused 120-worker 4-chip all-reduce + GR Write directly into worker-local H_RES (eliminates 2 gathers, 2 mcasts, 2
// barriers!).
static inline void allreduce_and_gr_write(uint32_t rows, uint32_t src_l1, const float inject_logit[8],
                                          bool src_is_f32) {
    const uint32_t dim = TT_Q38_DIM;
    const bool use_bf16_ag = (rows == 1u && g_ag_bf16);
    const uint32_t raw_bytes = rows * dim * (use_bf16_ag ? 2u : (src_is_f32 ? 4u : 2u));
    const uint32_t ag_bytes = (raw_bytes + 255u) & ~255u;
    const uint32_t my_ag_base = TT_Q38_L1_AG_BUF_ADDR + g_cfg.chip_idx * ag_bytes;

    if (rows == 1u) {
        if (use_bf16_ag && src_is_f32) {
            uint32_t s0 = 0u, s1 = 0u;
            q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
            const uint32_t cnt = s1 - s0;
            if (cnt > 0u) {
                const auto *sp = (const float *)src_l1;
                auto *dp = (uint16_t *)TT_Q38_SCRATCH_STATE;
                for (uint32_t i = 0u; i < cnt * 16u; ++i) {
                    dp[i] = q38_f32_to_bf16(sp[i]);
                }
            }
            gather_tiled_to_coord(160u, TT_Q38_SCRATCH_STATE, my_ag_base, 32u);
        } else {
            gather_tiled_to_coord(160u, src_l1, my_ag_base, src_is_f32 ? 64u : 32u);
        }
    } else if (src_is_f32) {
        // Zero-transpose strip-major [160][rows][16] FP32 gather -> ERISC1 AG -> SFPU sum4 -> compact BF16 mcast!
        if (rows == 8u) {
            gather_tiled_to_coord(160u, src_l1, my_ag_base, 512u);
        } else {
            uint32_t s0 = 0u, s1 = 0u;
            q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
            const uint32_t cnt = s1 - s0;
            if (cnt > 0u) {
                const auto *sp = (const float *)src_l1;
                auto *dp = (float *)TT_Q38_SCRATCH_STATE;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    for (uint32_t r = 0u; r < rows; ++r) {
                        const float *sr = sp + (i * 8u + r) * 16u;
                        float *dr = dp + (i * rows + r) * 16u;
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            dr[l] = sr[l];
                        }
                    }
                }
            }
            gather_tiled_to_coord(160u, TT_Q38_SCRATCH_STATE, my_ag_base, rows * 64u);
        }
        if (g_cfg.worker_idx == 0u) {
            ring_all_gather(ag_bytes);
            sfpu_sum4_f32_to_bf16(TT_Q38_L1_AG_BUF_ADDR, ag_bytes, g_cfg.num_chips, TT_Q38_SCRATCH_Y_AUX, rows * dim);
        }
        sync_chip_release_mcast(TT_Q38_SCRATCH_Y_AUX, rows * dim * 2u);
        uint32_t s0 = 0u, s1 = 0u;
        q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
        float coeff[8] = {};
        for (uint32_t r = 0u; r < rows; ++r) {
            coeff[r] = 2.0f * q38_sigmoid(0.25f * inject_logit[r]);
        }
        auto *res_io = (uint16_t *)TT_Q38_L1_H_RES_ADDR;
        const auto *blk_in = (const uint16_t *)TT_Q38_SCRATCH_Y_AUX;
        for (uint32_t s = s0; s < s1; ++s) {
            for (uint32_t r = 0u; r < rows; ++r) {
                uint16_t *rp_ptr = res_io + (s * 8u + r) * 16u;
                const uint16_t *bp = blk_in + (s * rows + r) * 16u;
                const float cf = coeff[r];
                for (uint32_t l = 0u; l < 16u; ++l) {
                    rp_ptr[l] = q38_f32_to_bf16(q38_bf16_to_f32(rp_ptr[l]) + cf * q38_bf16_to_f32(bp[l]));
                }
            }
        }
        return;
    } else {
        gather_tiled_to_coord(160u, src_l1, TT_Q38_SCRATCH_Y_AUX, 256u);
        if (g_cfg.worker_idx == 0u) {
            auto *dst = (uint16_t *)my_ag_base;
            const auto *src = (const uint16_t *)TT_Q38_SCRATCH_Y_AUX;
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t s = 0u; s < 160u; ++s) {
                    const uint16_t *sp = src + (s * 8u + r) * 16u;
                    uint16_t *dp = dst + r * dim + s * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        dp[l] = sp[l];
                    }
                }
            }
        }
    }

    if (rows == 1u && src_is_f32 && !use_bf16_ag) {
        if (g_h_res_f32_valid) {
            // Coordinator-owned H_RES_F32 path: zero mcast, zero extra barrier (next run_gr_read releases peers)!
            if (g_cfg.worker_idx == 0u) {
                ring_all_gather(ag_bytes);
                const float cf = 2.0f * q38_sigmoid(0.25f * inject_logit[0]);
                g_h_res_sum_sq = sfpu_sum4_gr_write_h_res(TT_Q38_L1_AG_BUF_ADDR, ag_bytes, g_cfg.num_chips,
                                                          TT_Q38_L1_H_RES_ADDR + 0x2000u, cf);
            }
            return;
        }
        if (g_cfg.worker_idx == 0u) {
            ring_all_gather(ag_bytes);
            sfpu_sum4_f32_to_bf16(TT_Q38_L1_AG_BUF_ADDR, ag_bytes, g_cfg.num_chips, TT_Q38_SCRATCH_Y_AUX, dim);
        }
        sync_chip_release_mcast(TT_Q38_SCRATCH_Y_AUX, dim * 2u);
        uint32_t s0 = 0u, s1 = 0u;
        q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
        const float cf = 2.0f * q38_sigmoid(0.25f * inject_logit[0]);
        auto *res_io = (uint16_t *)TT_Q38_L1_H_RES_ADDR;
        const auto *blk_in = (const uint16_t *)TT_Q38_SCRATCH_Y_AUX;
        for (uint32_t s = s0; s < s1; ++s) {
            uint16_t *rp_ptr = res_io + s * 16u;
            const uint16_t *bp = blk_in + s * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) {
                rp_ptr[l] = q38_f32_to_bf16(q38_bf16_to_f32(rp_ptr[l]) + cf * q38_bf16_to_f32(bp[l]));
            }
        }
        return;
    }

    if (g_cfg.worker_idx == 0u) {
        ring_all_gather(ag_bytes);
    }
    sync_chip_release_mcast(TT_Q38_L1_AG_BUF_ADDR, g_cfg.num_chips * ag_bytes);

    uint32_t s0 = 0u, s1 = 0u;
    q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
    const uint32_t rp = row_pitch(rows);
    float coeff[8] = {};
    for (uint32_t r = 0u; r < rows; ++r) {
        coeff[r] = 2.0f * q38_sigmoid(0.25f * inject_logit[r]);
    }
    const bool ag_is_f32 = src_is_f32 && !use_bf16_ag;
    auto *res_io = (uint16_t *)TT_Q38_L1_H_RES_ADDR;
    for (uint32_t s = s0; s < s1; ++s) {
        for (uint32_t r = 0u; r < rows; ++r) {
            uint16_t *rp_ptr = res_io + (s * rp + r) * 16u;
            const float cf = coeff[r];
            for (uint32_t l = 0u; l < 16u; ++l) {
                float acc = 0.0f;
                const uint32_t idx = r * dim + s * 16u + l;
                for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
                    const uint32_t base = TT_Q38_L1_AG_BUF_ADDR + c * ag_bytes;
                    if (ag_is_f32) {
                        acc += ((const float *)base)[idx];
                    } else {
                        acc += q38_bf16_to_f32(((const uint16_t *)base)[idx]);
                    }
                }
                const uint16_t blk_b = q38_f32_to_bf16(acc);
                rp_ptr[l] = q38_f32_to_bf16(q38_bf16_to_f32(rp_ptr[l]) + cf * q38_bf16_to_f32(blk_b));
            }
        }
    }
}

// Parallel 120-worker 4-chip all-reduce: worker-local FP32/BF16 -> ERISC1 AG -> 120w parallel sum -> dst_l1 BF16.
static inline void allreduce_vec_tiled(uint32_t total_strips, uint32_t rows, uint32_t src_l1, uint32_t dst_l1,
                                       bool src_is_f32) {
    const uint32_t dim = total_strips * 16u;
    const bool use_bf16_ag = (rows == 1u && g_ag_bf16);
    const uint32_t raw_bytes = rows * dim * (use_bf16_ag ? 2u : (src_is_f32 ? 4u : 2u));
    const uint32_t ag_bytes = (raw_bytes + 255u) & ~255u;
    const uint32_t my_ag_base = TT_Q38_L1_AG_BUF_ADDR + g_cfg.chip_idx * ag_bytes;

    if (rows == 1u) {
        if (use_bf16_ag && src_is_f32) {
            uint32_t s0 = 0u, s1 = 0u;
            q38_strip_range(total_strips, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
            const uint32_t cnt = s1 - s0;
            if (cnt > 0u) {
                const auto *sp = (const float *)src_l1;
                auto *dp = (uint16_t *)TT_Q38_SCRATCH_STATE;
                for (uint32_t i = 0u; i < cnt * 16u; ++i) {
                    dp[i] = q38_f32_to_bf16(sp[i]);
                }
            }
            gather_tiled_to_coord(total_strips, TT_Q38_SCRATCH_STATE, my_ag_base, 32u);
        } else {
            gather_tiled_to_coord(total_strips, src_l1, my_ag_base, src_is_f32 ? 64u : 32u);
        }
    } else if (src_is_f32 && ((rows * dim) & 63u) == 0u) {
        // Zero-transpose [total_strips][8][16] FP32 gather -> ERISC1 AG -> SFPU sum4 directly into dst_l1!
        // Saves 2 barriers + 40 KB gather + extra mcast on all R=2..8 rows!
        const uint32_t ag8_bytes = total_strips * 512u; // 81,920 B == 80 KB AG slot
        const uint32_t my_ag8 = TT_Q38_L1_AG_BUF_ADDR + g_cfg.chip_idx * ag8_bytes;
        gather_tiled_to_coord(total_strips, src_l1, my_ag8, 512u);
        if (g_cfg.worker_idx == 0u) {
            ring_all_gather(ag8_bytes);
            sfpu_sum4_f32_to_bf16(TT_Q38_L1_AG_BUF_ADDR, ag8_bytes, g_cfg.num_chips, dst_l1, total_strips * 128u);
        }
        sync_chip_release_mcast(dst_l1, total_strips * 256u);
        return;
    } else {
        gather_tiled_to_coord(total_strips, src_l1, TT_Q38_SCRATCH_Y_AUX, src_is_f32 ? 512u : 256u);
        if (g_cfg.worker_idx == 0u) {
            if (src_is_f32) {
                auto *dst = (float *)my_ag_base;
                const auto *src = (const float *)TT_Q38_SCRATCH_Y_AUX;
                for (uint32_t r = 0u; r < rows; ++r) {
                    for (uint32_t s = 0u; s < total_strips; ++s) {
                        const float *sp = src + (s * 8u + r) * 16u;
                        float *dp = dst + r * dim + s * 16u;
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            dp[l] = sp[l];
                        }
                    }
                }
            } else {
                auto *dst = (uint16_t *)my_ag_base;
                const auto *src = (const uint16_t *)TT_Q38_SCRATCH_Y_AUX;
                for (uint32_t r = 0u; r < rows; ++r) {
                    for (uint32_t s = 0u; s < total_strips; ++s) {
                        const uint16_t *sp = src + (s * 8u + r) * 16u;
                        uint16_t *dp = dst + r * dim + s * 16u;
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            dp[l] = sp[l];
                        }
                    }
                }
            }
        }
    }

    if (rows == 1u && src_is_f32 && !use_bf16_ag && (dim & 63u) == 0u) {
        if (g_cfg.worker_idx == 0u) {
            ring_all_gather(ag_bytes);
            sfpu_sum4_f32_to_bf16(TT_Q38_L1_AG_BUF_ADDR, ag_bytes, g_cfg.num_chips, dst_l1, dim);
        }
        sync_chip_release_mcast(dst_l1, dim * 2u);
        return;
    }

    if (g_cfg.worker_idx == 0u) {
        ring_all_gather(ag_bytes);
    }
    sync_chip_release_mcast(TT_Q38_L1_AG_BUF_ADDR, g_cfg.num_chips * ag_bytes);

    uint32_t s0 = 0u;
    uint32_t s1 = 0u;
    q38_strip_range(total_strips, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
    const uint32_t rp = row_pitch(rows);
    const uint32_t count = s1 - s0;
    const bool ag_is_f32 = src_is_f32 && !use_bf16_ag;
    auto *loc_out = (uint16_t *)TT_Q38_SCRATCH_Y_LOCAL;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t s = s0 + i;
        for (uint32_t r = 0u; r < rp; ++r) {
            uint16_t *op = loc_out + (i * rp + r) * 16u;
            if (r >= rows) {
                for (uint32_t l = 0u; l < 16u; ++l) {
                    op[l] = 0u;
                }
                continue;
            }
            for (uint32_t l = 0u; l < 16u; ++l) {
                float acc = 0.0f;
                const uint32_t idx = r * dim + s * 16u + l;
                for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
                    const uint32_t base = TT_Q38_L1_AG_BUF_ADDR + c * ag_bytes;
                    if (ag_is_f32) {
                        acc += ((const float *)base)[idx];
                    } else {
                        acc += q38_bf16_to_f32(((const uint16_t *)base)[idx]);
                    }
                }
                op[l] = q38_f32_to_bf16(acc);
            }
        }
    }
    const uint32_t eb = bf16_strip_bytes(rows);
    gather_tiled_to_coord(total_strips, TT_Q38_SCRATCH_Y_LOCAL, dst_l1, eb, true);
}

// Zero-centered RMSNorm over flat (rows==1) or tiled (rows>1) [160] BF16 (2560-wide or 10240-wide global_4chip).
// Supports untagged ch0 BF16 w, bit-0 8-ch striped BF16 w, AND bit-1 ch0 FP32 (1+w) for rows>1 single-copy prefill!
static inline void rms_norm_tiled(uint32_t in_l1, uint32_t w_dram_addr, uint32_t out_l1, uint32_t rows,
                                  bool global_4chip) {
    uint32_t s0 = 0u;
    uint32_t s1 = 0u;
    q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
    const uint32_t rp = row_pitch(rows);
    const bool striped_w = (w_dram_addr & 1u) != 0u;
    const bool fp32_plus1_w = (w_dram_addr & 2u) != 0u;
    const uint32_t dnoc = noc_base(g_cfg.dram_noc);

    if (striped_w) {
        if (s1 > s0) {
            const uint32_t max_s = (160u + g_cfg.num_workers - 1u) / g_cfg.num_workers;
            const uint32_t slot_b = ((max_s * 32u) + 63u) & ~63u;
            noc_read_chunked_async(dnoc, g_cfg.dram_coord, (w_dram_addr & ~63u) + g_cfg.dram_sub * slot_b,
                                   TT_Q38_L1_NORM_W_ADDR, slot_b, 0u, 0u);
        }
    } else if (g_cfg.worker_idx == 0u) {
        noc_read_chunked_async(NOC0_BASE, g_cfg.dram_ch0_coords[0], w_dram_addr & ~63u, TT_Q38_L1_NORM_W_ADDR,
                               fp32_plus1_w ? (TT_Q38_DIM * 4u) : (TT_Q38_DIM * 2u), ID_UNI, 0u);
    }
    float local_sq[8] = {};
    const auto *in = (const uint16_t *)in_l1;
    for (uint32_t s = s0; s < s1; ++s) {
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint16_t *p = in + (s * rp + r) * 16u;
            float acc = local_sq[r];
            for (uint32_t l = 0u; l < 16u; ++l) {
                const float v = q38_bf16_to_f32(p[l]);
                acc += v * v;
            }
            local_sq[r] = acc;
        }
    }

    auto *my_red = (float *)(TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 32u);
    for (uint32_t r = 0u; r < rows; ++r) {
        my_red[r] = local_sq[r];
    }
    if (g_cfg.worker_idx != 0u) {
        noc_write_posted_coord(TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 32u,
                               TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 32u, rows * 4u);
    }
    sync_chip();

    if (g_cfg.worker_idx == 0u) {
        float sum_sq[8] = {};
        for (uint32_t w = 0u; w < g_cfg.num_workers; ++w) {
            const auto *rp_f = (const float *)(TT_Q38_L1_REDUCE_ADDR + w * 32u);
            for (uint32_t r = 0u; r < rows; ++r) {
                sum_sq[r] += rp_f[r];
            }
        }
        if (global_4chip && g_cfg.num_chips > 1u) {
            auto *ag_my = (float *)(TT_Q38_L1_AG_BUF_ADDR + g_cfg.chip_idx * 256u);
            for (uint32_t r = 0u; r < 8u; ++r) {
                ag_my[r] = sum_sq[r];
            }
            ring_all_gather(256u);
            for (uint32_t r = 0u; r < rows; ++r) {
                float tot = 0.0f;
                for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
                    tot += ((const float *)(TT_Q38_L1_AG_BUF_ADDR + c * 256u))[r];
                }
                sum_sq[r] = tot;
            }
        }
        const float inv_width =
            (global_4chip && g_cfg.num_chips == 4u) ? (1.0f / float(TT_Q38_DIM * 4u)) : (1.0f / float(TT_Q38_DIM));
        auto *inv_out = (float *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u);
        for (uint32_t r = 0u; r < rows; ++r) {
            inv_out[r] = q38_rsqrtf(sum_sq[r] * inv_width + kRmsEps);
        }
        if (!striped_w) {
            noc_wait_id(NOC0_BASE, ID_UNI);
            FENCE();
            mcast_all_workers(TT_Q38_L1_REDUCE_ADDR + 0x3C00u, 32u);
        }
    }
    if (striped_w) {
        sync_chip_release_mcast(TT_Q38_L1_REDUCE_ADDR + 0x3C00u, 32u);
        if (s1 > s0) {
            noc_wait_id(dnoc, 0u);
            FENCE();
        }
    } else {
        sync_chip_release_mcast(TT_Q38_L1_NORM_W_ADDR, fp32_plus1_w ? (TT_Q38_DIM * 4u) : (TT_Q38_DIM * 2u));
    }

    const auto *inv_rms = (const float *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u);
    const auto *nw = (const uint16_t *)TT_Q38_L1_NORM_W_ADDR;
    const auto *nw_f32 = (const float *)TT_Q38_L1_NORM_W_ADDR;
    auto *loc_out = (uint16_t *)TT_Q38_SCRATCH_Y_LOCAL;
    const uint32_t count = s1 - s0;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t s = s0 + i;
        const uint16_t *wptr = striped_w ? (nw + i * 16u) : (nw + s * 16u);
        const float *wptr_f = nw_f32 + s * 16u;
        for (uint32_t r = 0u; r < rp; ++r) {
            uint16_t *dp = loc_out + (i * rp + r) * 16u;
            if (r >= rows) {
                for (uint32_t l = 0u; l < 16u; ++l) {
                    dp[l] = 0u;
                }
                continue;
            }
            const uint16_t *sp = in + (s * rp + r) * 16u;
            const float ir = inv_rms[r];
            for (uint32_t l = 0u; l < 16u; ++l) {
                const float v = q38_bf16_to_f32(sp[l]);
                const float w = fp32_plus1_w ? wptr_f[l] : (1.0f + q38_bf16_to_f32(wptr[l]));
                dp[l] = q38_f32_to_bf16(v * ir * w);
            }
        }
    }
    const uint32_t eb = bf16_strip_bytes(rows);
    gather_tiled_to_coord(160u, TT_Q38_SCRATCH_Y_LOCAL, out_l1, eb, true);
}

// Stream-sharded GR Read: supports fused 21-strip down_proj+inject (0 ch0 reads, 0 20KB mcast, -2 barriers!).
static inline void run_gr_read(const Qwen38GrDesc &gr, uint32_t rows, float out_inject_logit[8]) {
    const uint32_t t_gr0 = wall_clock();
    const uint32_t rp = row_pitch(rows);
    if (rows == 1u && (gr.hc_norm_addr & 2u) != 0u && !g_ag_bf16) {
        // Coordinator-only SFPU RMSNorm (1 single sync_chip_release_mcast vs 4 barriers + 2 gathers!).
        if (g_cfg.worker_idx == 0u) {
            noc_read_chunked_async(NOC0_BASE, g_cfg.dram_ch0_coords[0], gr.hc_norm_addr & ~63u, TT_Q38_L1_NORM_W_ADDR,
                                   TT_Q38_DIM * 4u, ID_UNI, 0u);
            if (!g_h_res_f32_valid) {
                const auto *hb = (const uint16_t *)TT_Q38_L1_H_RES_ADDR;
                auto *hf = (float *)(TT_Q38_L1_H_RES_ADDR + 0x2000u);
                float sq = 0.0f;
                for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                    const float v = q38_bf16_to_f32(hb[i]);
                    hf[i] = v;
                    sq += v * v;
                }
                g_h_res_sum_sq = sq;
            }
            const float inv_rms = q38_rsqrtf(g_h_res_sum_sq * (1.0f / float(TT_Q38_DIM)) + kRmsEps);
            noc_wait_id(NOC0_BASE, ID_UNI);
            FENCE();
            sfpu_rms_norm_2560_f32_to_bf16(TT_Q38_L1_H_RES_ADDR + 0x2000u, TT_Q38_L1_NORM_W_ADDR,
                                           TT_Q38_L1_NORM_RES_ADDR, inv_rms);
        }
        g_h_res_f32_valid = true;
        sync_chip_release_mcast(TT_Q38_L1_NORM_RES_ADDR, TT_Q38_DIM * 2u);
    } else {
        rms_norm_tiled(TT_Q38_L1_H_RES_ADDR, gr.hc_norm_addr, TT_Q38_L1_NORM_RES_ADDR, rows, false);
    }

    const bool fused_inj = (gr.down_proj.total_strips == 21u);
    const bool ksplit_down =
        ((gr.down_proj.dram_addr & 1u) != 0u && gr.down_proj.max_strips_per_w == 1u && g_cfg.num_workers >= 48u);
    const uint32_t down_part_stride = 24u * rows * 64u;
    if (ksplit_down) {
        // 4x K-split (21 x 4 = 84 workers, 10.8 KB/worker!) for BOTH rows==1 and rows=2..8!
        run_local_mat_ksplit4(gr.down_proj, TT_Q38_L1_NORM_RES_ADDR, TT_Q38_SCRATCH_Y_AUX, down_part_stride, rows);
        sync_chip();
    } else {
        if (!fused_inj && gr.inject_w_addr != 0u && g_cfg.worker_idx == 0u) {
            noc_read_chunked_async(NOC0_BASE, g_cfg.dram_ch0_coords[0], gr.inject_w_addr, TT_Q38_SCRATCH_STATE,
                                   4u * TT_Q38_DIM * 2u, ID_UNI, 0u);
        }
        run_local_mat(gr.down_proj, TT_Q38_L1_NORM_RES_ADDR, TT_Q38_SCRATCH_Y_LOCAL, true, rows);
        gather_tiled_to_coord(gr.down_proj.total_strips, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX,
                              f32_strip_bytes(rows));
    }

    if (!fused_inj && gr.inject_w_addr != 0u) {
        if (g_cfg.worker_idx == 0u) {
            noc_wait_id(NOC0_BASE, ID_UNI);
            FENCE();
        }
        sync_chip_release_mcast(TT_Q38_SCRATCH_STATE, 4u * TT_Q38_DIM * 2u);
        uint32_t s0 = 0u;
        uint32_t s1 = 0u;
        q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
        float inj[8][4] = {};
        if (s1 > s0) {
            const auto *nr = (const uint16_t *)TT_Q38_L1_NORM_RES_ADDR;
            const auto *iw_all = (const uint16_t *)TT_Q38_SCRATCH_STATE;
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint16_t *iw = iw_all + k * TT_Q38_DIM;
                for (uint32_t s = s0; s < s1; ++s) {
                    for (uint32_t r = 0u; r < rows; ++r) {
                        const uint16_t *np = nr + (s * rp + r) * 16u;
                        float acc = inj[r][k];
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            acc += q38_bf16_to_f32(iw[s * 16u + l]) * q38_bf16_to_f32(np[l]);
                        }
                        inj[r][k] = acc;
                    }
                }
            }
        }
        auto *my_r = (float *)(TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 128u);
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t k = 0u; k < 4u; ++k) {
                my_r[r * 4u + k] = inj[r][k];
            }
        }
        if (g_cfg.worker_idx != 0u) {
            noc_write_posted_coord(TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 128u,
                                   TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 128u, rows * 16u);
        }
        sync_chip();
    }

    const uint32_t ag_bytes = rows * 384u * 4u;
    if (g_cfg.worker_idx == 0u) {
        auto *my_ag = (float *)(TT_Q38_L1_AG_BUF_ADDR + g_cfg.chip_idx * ag_bytes);
        if (ksplit_down && rows == 1u) {
            // 24 strips = 384 floats = 1536 B == ag_bytes! Sum all 4 K-splits directly into my_ag!
            sfpu_sum4_f32_to_f32(TT_Q38_SCRATCH_Y_AUX, down_part_stride, 4u,
                                 TT_Q38_L1_AG_BUF_ADDR + g_cfg.chip_idx * ag_bytes, 384u);
        } else {
            const uint32_t lr_addr =
                ksplit_down ? (TT_Q38_SCRATCH_Y_AUX + 4u * down_part_stride) : TT_Q38_SCRATCH_Y_AUX;
            if (ksplit_down) {
                sfpu_sum4_f32_to_f32(TT_Q38_SCRATCH_Y_AUX, down_part_stride, 4u, lr_addr, rows * 384u);
            }
            const auto *lr_src = (const float *)lr_addr;
            const uint32_t lr_rp = ksplit_down ? rows : rp;
            for (uint32_t r = 0u; r < rows; ++r) {
                float *row_out = my_ag + r * 384u;
                for (uint32_t s = 0u; s < 20u; ++s) {
                    const float *sp = lr_src + (s * lr_rp + r) * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        row_out[s * 16u + l] = sp[l];
                    }
                }
                for (uint32_t k = 0u; k < 4u; ++k) {
                    float acc = 0.0f;
                    if (fused_inj) {
                        acc = lr_src[(20u * lr_rp + r) * 16u + k];
                    } else if (gr.inject_w_addr != 0u) {
                        for (uint32_t w = 0u; w < g_cfg.num_workers; ++w) {
                            acc += ((const float *)(TT_Q38_L1_REDUCE_ADDR + w * 128u))[r * 4u + k];
                        }
                    }
                    row_out[320u + k] = acc;
                }
            }
        }
        ring_all_gather(ag_bytes);
        if (rows == 1u) {
            float inj_sum = 0.0f;
            for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
                inj_sum += ((const float *)(TT_Q38_L1_AG_BUF_ADDR + c * ag_bytes))[320u + g_cfg.chip_idx];
            }
            sfpu_sum4_silu_320_to_bf16(TT_Q38_L1_AG_BUF_ADDR, ag_bytes, g_cfg.num_chips, TT_Q38_SCRATCH_Y_AUX);
            *(float *)(TT_Q38_SCRATCH_Y_AUX + 640u) = inj_sum;
        } else {
            auto *inj_dst = (float *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u);
            for (uint32_t r = 0u; r < rows; ++r) {
                float inj_sum = 0.0f;
                for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
                    inj_sum += ((const float *)(TT_Q38_L1_AG_BUF_ADDR + c * ag_bytes))[r * 384u + 320u + g_cfg.chip_idx];
                }
                inj_dst[r] = inj_sum;
            }
            mcast_all_workers(TT_Q38_L1_REDUCE_ADDR + 0x3C00u, 32u);
        }
    }
    if (rows == 1u) {
        sync_chip_release_mcast(TT_Q38_SCRATCH_Y_AUX, 672u);
        out_inject_logit[0] = *(const float *)(TT_Q38_SCRATCH_Y_AUX + 640u);
        for (uint32_t r = 1u; r < 8u; ++r) {
            out_inject_logit[r] = 0.0f;
        }
    } else {
        sync_chip_release_mcast(TT_Q38_L1_AG_BUF_ADDR, g_cfg.num_chips * ag_bytes);

        uint32_t ls0 = 0u;
        uint32_t ls1 = 0u;
        q38_strip_range(20u, g_cfg.worker_idx, g_cfg.num_workers, ls0, ls1);
        auto *act_loc = (uint16_t *)TT_Q38_SCRATCH_Y_LOCAL;
        for (uint32_t i = 0u; i < ls1 - ls0; ++i) {
            const uint32_t s = ls0 + i;
            for (uint32_t r = 0u; r < rp; ++r) {
                uint16_t *op = act_loc + (i * rp + r) * 16u;
                if (r >= rows) {
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        op[l] = 0u;
                    }
                    continue;
                }
                for (uint32_t l = 0u; l < 16u; ++l) {
                    float sum = 0.0f;
                    const uint32_t idx = r * 384u + s * 16u + l;
                    for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
                        sum += ((const float *)(TT_Q38_L1_AG_BUF_ADDR + c * ag_bytes))[idx];
                    }
                    op[l] = q38_f32_to_bf16(q38_silu(sum * 0.25f));
                }
            }
        }
        const uint32_t act_sb = bf16_strip_bytes(rows);
        gather_tiled_to_coord(20u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX, act_sb, true);

        const auto *inj_bcast = (const float *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u);
        for (uint32_t r = 0u; r < 8u; ++r) {
            out_inject_logit[r] = (r < rows) ? inj_bcast[r] : 0.0f;
        }
    }

    const uint32_t count = run_local_mat(gr.up_proj, TT_Q38_SCRATCH_Y_AUX, TT_Q38_SCRATCH_Y_LOCAL, true, rows);
    uint32_t s0 = 0u;
    uint32_t s1 = 0u;
    q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
    auto *gl = (float *)TT_Q38_SCRATCH_Y_LOCAL;
    const auto *nr = (const uint16_t *)TT_Q38_L1_NORM_RES_ADDR;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t s = s0 + i;
        for (uint32_t r = 0u; r < rows; ++r) {
            float *gp = gl + (i * rp + r) * 16u;
            const uint16_t *np = nr + (s * rp + r) * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) {
                gp[l] = 0.25f * q38_sigmoid(gp[l]) * q38_bf16_to_f32(np[l]);
            }
        }
    }
    allreduce_vec_tiled(160u, rows, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_L1_X_ACT_ADDR, true);
    if (g_cfg.worker_idx == 0u) {
        g_sub_cyc[0] += wall_clock() - t_gr0;
    }
}

// Stream-sharded GR Write: every worker updates its own [s0..s1) slice of H_RES locally (0 barriers if !gather_h_res!).
static inline void run_gr_write(uint32_t block_out_l1, const float inject_logit[8], uint32_t rows,
                                bool gather_h_res = false) {
    uint32_t s0 = 0u;
    uint32_t s1 = 0u;
    q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
    const uint32_t rp = row_pitch(rows);
    float coeff[8] = {};
    for (uint32_t r = 0u; r < rows; ++r) {
        coeff[r] = 2.0f * q38_sigmoid(0.25f * inject_logit[r]);
    }
    auto *res_io = (uint16_t *)TT_Q38_L1_H_RES_ADDR;
    const auto *blk_in = (const uint16_t *)block_out_l1;
    auto *loc_out = (uint16_t *)TT_Q38_SCRATCH_Y_LOCAL;
    const uint32_t count = s1 - s0;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t s = s0 + i;
        for (uint32_t r = 0u; r < rp; ++r) {
            uint16_t *rp_ptr = res_io + (s * rp + r) * 16u;
            uint16_t *dp = gather_h_res ? (loc_out + (i * rp + r) * 16u) : rp_ptr;
            if (r >= rows) {
                for (uint32_t l = 0u; l < 16u; ++l) {
                    dp[l] = 0u;
                }
                continue;
            }
            const uint16_t *bp = blk_in + (s * rp + r) * 16u;
            const float c = coeff[r];
            for (uint32_t l = 0u; l < 16u; ++l) {
                const uint16_t v = q38_f32_to_bf16(q38_bf16_to_f32(rp_ptr[l]) + c * q38_bf16_to_f32(bp[l]));
                rp_ptr[l] = v;
                if (gather_h_res) {
                    dp[l] = v;
                }
            }
        }
    }
    if (gather_h_res) {
        const uint32_t eb = bf16_strip_bytes(rows);
        gather_tiled_to_coord(160u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_L1_H_RES_ADDR, eb);
        if (g_cfg.worker_idx == 0u) {
            mcast_all_workers(TT_Q38_L1_H_RES_ADDR, 160u * eb);
        }
        sync_chip();
    }
}

static inline void sync_h_res_all(uint32_t rows) {
    uint32_t s0 = 0u;
    uint32_t s1 = 0u;
    q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
    const uint32_t eb = bf16_strip_bytes(rows);
    const uint32_t count = s1 - s0;
    if (count > 0u && g_cfg.worker_idx != 0u) {
        noc_write_sync(gather_noc(), g_cfg.coord_noc, TT_Q38_L1_H_RES_ADDR + s0 * eb, TT_Q38_L1_H_RES_ADDR + s0 * eb,
                       count * eb);
    }
    sync_chip();
    if (g_cfg.worker_idx == 0u) {
        mcast_all_workers(TT_Q38_L1_H_RES_ADDR, 160u * eb);
    }
    sync_chip();
}

[[gnu::noinline]] static void run_ple_step(const Qwen38PleDesc &ple, uint32_t pos, uint32_t rows) {
    const uint32_t rp = row_pitch(rows);
    const uint32_t eb = bf16_strip_bytes(rows);
    if (g_cfg.worker_idx == 0u) {
        // Host writes PLE_EMB_ADDR to chip 0 only (5 KB for R=1, 40 KB for R=2..8) -> chip 0 ERISC1-broadcasts!
        if (g_cfg.num_chips > 1u) {
            const uint32_t ple_bytes = 160u * eb;
            if (g_cfg.chip_idx == 0u) {
                auto *d = (uint32_t *)TT_Q38_L1_AG_BUF_ADDR;
                const auto *s = (const uint32_t *)TT_Q38_L1_PLE_EMB_ADDR;
                for (uint32_t i = 0u; i < ple_bytes / 4u; ++i) {
                    d[i] = s[i];
                }
            }
            ring_all_gather(ple_bytes);
            if (g_cfg.chip_idx != 0u) {
                auto *d = (uint32_t *)TT_Q38_L1_PLE_EMB_ADDR;
                const auto *s = (const uint32_t *)TT_Q38_L1_AG_BUF_ADDR;
                for (uint32_t i = 0u; i < ple_bytes / 4u; ++i) {
                    d[i] = s[i];
                }
            }
        }
    }
    sync_chip_release_mcast(TT_Q38_L1_PLE_EMB_ADDR, 160u * eb);

    run_local_mat(ple.key_proj, TT_Q38_L1_PLE_EMB_ADDR, TT_Q38_SCRATCH_Y_LOCAL, false, rows);
    gather_tiled_to_coord(160u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX, eb);

    run_local_mat(ple.value_proj, TT_Q38_L1_PLE_EMB_ADDR, TT_Q38_SCRATCH_Y_LOCAL, false, rows);
    gather_tiled_to_coord(160u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX + 0xA000u, eb);

    // Broadcast key, val, norms, conv_w, and conv_hist so all 120 workers execute PLE in parallel (~0.04 ms vs 1.09
    // ms)!
    if (g_cfg.worker_idx == 0u) {
        noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ple.norm_key_addr, TT_Q38_L1_NORM_W_ADDR, 5120u);
        noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ple.norm_query_addr, TT_Q38_L1_NORM_W_ADDR + 5120u, 5120u);
        noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ple.norm_conv_addr, TT_Q38_L1_NORM_W_ADDR + 10240u, 5120u);
        noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ple.conv_w_addr, TT_Q38_SCRATCH_STATE, 20480u);
        noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ple.conv_hist_addr, TT_Q38_SCRATCH_KV_BUF, 46080u);
        mcast_all_workers(TT_Q38_SCRATCH_Y_AUX, 160u * eb);
        mcast_all_workers(TT_Q38_SCRATCH_Y_AUX + 0xA000u, 160u * eb);
        mcast_all_workers(TT_Q38_L1_NORM_W_ADDR, 15360u);
        mcast_all_workers(TT_Q38_SCRATCH_STATE, 20480u);
        mcast_all_workers(TT_Q38_SCRATCH_KV_BUF, 46080u);
    }
    sync_chip();

    uint32_t s0 = 0u, s1 = 0u;
    q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
    const auto *key_t = (const uint16_t *)TT_Q38_SCRATCH_Y_AUX;
    const auto *val_t = (const uint16_t *)(TT_Q38_SCRATCH_Y_AUX + 0xA000u);
    auto *res_t = (uint16_t *)TT_Q38_L1_H_RES_ADDR;
    const auto *nk = (const uint16_t *)TT_Q38_L1_NORM_W_ADDR;
    const auto *nq = (const uint16_t *)(TT_Q38_L1_NORM_W_ADDR + 5120u);
    const auto *nc = (const uint16_t *)(TT_Q38_L1_NORM_W_ADDR + 10240u);
    const auto *cw = (const uint16_t *)TT_Q38_SCRATCH_STATE;
    auto *hist = (uint16_t *)TT_Q38_SCRATCH_KV_BUF;

    for (uint32_t r = 0u; r < rows; ++r) {
        if (g_batched) {
            if (g_cfg.worker_idx == 0u) {
                noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ple.conv_hist_addr + g_batch_slot[r] * 46080u,
                              TT_Q38_SCRATCH_KV_BUF, 46080u);
                mcast_all_workers(TT_Q38_SCRATCH_KV_BUF, 46080u);
            }
            sync_chip();
        }
        // Pass 1: parallel k_sq & q_sq.
        float lk_sq = 0.0f, lq_sq = 0.0f;
        for (uint32_t s = s0; s < s1; ++s) {
            const uint32_t base = (s * rp + r) * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) {
                const float kv = q38_bf16_to_f32(key_t[base + l]);
                const float qv = q38_bf16_to_f32(res_t[base + l]);
                lk_sq += kv * kv;
                lq_sq += qv * qv;
            }
        }
        auto *my_r = (float *)(TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 32u);
        my_r[0] = lk_sq;
        my_r[1] = lq_sq;
        if (g_cfg.worker_idx != 0u) {
            noc_write_sync(gather_noc(), g_cfg.coord_noc, TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 32u,
                           TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 32u, 16u);
        }
        sync_chip();
        if (g_cfg.worker_idx == 0u) {
            float k_sq = 0.0f, q_sq = 0.0f;
            for (uint32_t w = 0u; w < g_cfg.num_workers; ++w) {
                const auto *p = (const float *)(TT_Q38_L1_REDUCE_ADDR + w * 32u);
                k_sq += p[0];
                q_sq += p[1];
            }
            auto *sc = (float *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u);
            sc[0] = q38_rsqrtf(k_sq * (1.0f / float(TT_Q38_DIM)) + kRmsEps);
            sc[1] = q38_rsqrtf(q_sq * (1.0f / float(TT_Q38_DIM)) + kRmsEps);
            mcast_all_workers(TT_Q38_L1_REDUCE_ADDR + 0x3C00u, 16u);
        }
        sync_chip();

        // Pass 2: parallel dot(key_norm, query_norm).
        const float ik = ((const float *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u))[0];
        const float iq = ((const float *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u))[1];
        float ldot = 0.0f;
        for (uint32_t s = s0; s < s1; ++s) {
            const uint32_t base = (s * rp + r) * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) {
                const uint32_t i = s * 16u + l;
                const float kn = q38_bf16_to_f32(
                    q38_f32_to_bf16(q38_bf16_to_f32(key_t[base + l]) * ik * (1.0f + q38_bf16_to_f32(nk[i]))));
                const float qn = q38_bf16_to_f32(
                    q38_f32_to_bf16(q38_bf16_to_f32(res_t[base + l]) * iq * (1.0f + q38_bf16_to_f32(nq[i]))));
                ldot += kn * qn;
            }
        }
        my_r[0] = ldot;
        if (g_cfg.worker_idx != 0u) {
            noc_write_sync(gather_noc(), g_cfg.coord_noc, TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 32u,
                           TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 32u, 16u);
        }
        sync_chip();
        if (g_cfg.worker_idx == 0u) {
            float dot = 0.0f;
            for (uint32_t w = 0u; w < g_cfg.num_workers; ++w) {
                dot += ((const float *)(TT_Q38_L1_REDUCE_ADDR + w * 32u))[0];
            }
            dot = dot * kInvSqrt2560;
            const float ad = q38_fabsf(dot);
            const float root = q38_sqrtf(ad > 1e-6f ? ad : 1e-6f);
            auto *sc = (float *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u);
            sc[0] = q38_sigmoid(dot == 0.0f ? 0.0f : (dot < 0.0f ? -root : root));
            mcast_all_workers(TT_Q38_L1_REDUCE_ADDR + 0x3C00u, 16u);
        }
        sync_chip();

        // Pass 3: parallel gated = value * gate + g_sq.
        const float gate = ((const float *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u))[0];
        auto *loc_gated = (uint16_t *)TT_Q38_SCRATCH_Y_LOCAL;
        float lg_sq = 0.0f;
        for (uint32_t s = s0; s < s1; ++s) {
            const uint32_t base = (s * rp + r) * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) {
                const uint16_t gb = q38_f32_to_bf16(q38_bf16_to_f32(val_t[base + l]) * gate);
                loc_gated[(s - s0) * 16u + l] = gb;
                const float gf = q38_bf16_to_f32(gb);
                lg_sq += gf * gf;
            }
        }
        my_r[0] = lg_sq;
        if (g_cfg.worker_idx != 0u) {
            noc_write_sync(gather_noc(), g_cfg.coord_noc, TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 32u,
                           TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 32u, 16u);
        }
        sync_chip();
        if (g_cfg.worker_idx == 0u) {
            float g_sq = 0.0f;
            for (uint32_t w = 0u; w < g_cfg.num_workers; ++w) {
                g_sq += ((const float *)(TT_Q38_L1_REDUCE_ADDR + w * 32u))[0];
            }
            auto *sc = (float *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u);
            sc[0] = q38_rsqrtf(g_sq * (1.0f / float(TT_Q38_DIM)) + kRmsEps);
            mcast_all_workers(TT_Q38_L1_REDUCE_ADDR + 0x3C00u, 16u);
        }
        sync_chip();

        // Pass 4: parallel norm_conv + dilated causal conv1d + residual add + history slot update!
        const float ig = ((const float *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u))[0];
        const uint32_t slot = (g_batched ? g_batch_pos[r] : (pos + r)) % TT_Q38_PLE_CONV_SLOTS;
        auto *loc_normed = (uint16_t *)(TT_Q38_SCRATCH_Y_LOCAL + 0x1000u);
        for (uint32_t s = s0; s < s1; ++s) {
            const uint32_t base = (s * rp + r) * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) {
                const uint32_t i = s * 16u + l;
                const uint16_t gb = loc_gated[(s - s0) * 16u + l];
                const uint16_t nb = q38_f32_to_bf16(q38_bf16_to_f32(gb) * ig * (1.0f + q38_bf16_to_f32(nc[i])));
                loc_normed[(s - s0) * 16u + l] = nb;
                const uint16_t *w = cw + i * 4u;
                float sum = q38_bf16_to_f32(nb) * q38_bf16_to_f32(w[3]);
                for (uint32_t tap = 0u; tap < 3u; ++tap) {
                    const uint32_t s_idx = (slot + tap * TT_Q38_PLE_CONV_DILATION) % TT_Q38_PLE_CONV_SLOTS;
                    sum += q38_bf16_to_f32(hist[s_idx * TT_Q38_DIM + i]) * q38_bf16_to_f32(w[tap]);
                }
                const float sb = q38_bf16_to_f32(q38_f32_to_bf16(sum));
                const uint16_t co = q38_f32_to_bf16(q38_silu(sb));
                const uint16_t added = q38_f32_to_bf16(q38_bf16_to_f32(co) + q38_bf16_to_f32(gb));
                res_t[base + l] = q38_f32_to_bf16(q38_bf16_to_f32(added) + q38_bf16_to_f32(res_t[base + l]));
                hist[slot * TT_Q38_DIM + i] = nb;
            }
        }
        // Gather updated history slot to coordinator & write 5120 B back to DRAM ch 0.
        if (s1 > s0) {
            const uint32_t dst_h = TT_Q38_SCRATCH_KV_BUF + slot * 5120u + s0 * 32u;
            if (g_cfg.worker_idx != 0u) {
                noc_write_sync(gather_noc(), g_cfg.coord_noc, dst_h, TT_Q38_SCRATCH_Y_LOCAL + 0x1000u, (s1 - s0) * 32u);
            }
        }
        sync_chip();
        if (g_cfg.worker_idx == 0u) {
            const uint32_t hist_base = ple.conv_hist_addr + (g_batched ? (g_batch_slot[r] * 46080u) : 0u);
            noc_write_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], hist_base + slot * 5120u,
                           TT_Q38_SCRATCH_KV_BUF + slot * 5120u, 5120u);
            if (g_save_ckpt && ple.ple_ckpt_addr != 0u && r + 1u < rows && r < 4u) {
                noc_write_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ple.ple_ckpt_addr + r * 46080u,
                               TT_Q38_SCRATCH_KV_BUF, 46080u);
            }
            if (!g_batched && r + 1u < rows) {
                mcast_all_workers(TT_Q38_SCRATCH_KV_BUF + slot * 5120u, 5120u);
            }
        }
        sync_chip();
    }
}

} // namespace q38fw
