// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Parallel 120-worker TP4 MoE kernel (512 BFP4 routed experts, top-10, 160/chip + BFP8 shared + BF16 router).
// P3 Wave 1: parallel router exp + LDM top-10, 100w parallel SwiGLU, flattened cross-expert pipelined down_proj,
// compact R=1 (3.2 KB) hidden, and parallel 120w ERISC1 all-reduce!
#pragma once

#include "qwen38_brisc_gr_ple.h"

namespace q38fw {

struct MoeRouteInfo {
    uint32_t top_experts[TT_Q38_MAX_ROWS][TT_Q38_TOP_K]; // 320 B
    float top_weights[TT_Q38_MAX_ROWS][TT_Q38_TOP_K];    // 320 B
    float sh_gate[TT_Q38_MAX_ROWS];                      // 32 B
};
static_assert(sizeof(MoeRouteInfo) <= 0x400u);

[[gnu::noinline]] static void run_moe_core(const Qwen38LayerDesc &ld, uint32_t rows,
                                           uint32_t out_top_exp[TT_Q38_TOP_K], const float inject_logit[8] = nullptr) {
    const uint32_t t_m0 = wall_clock();
    const uint32_t dnoc = noc_base(g_cfg.dram_noc);
    const uint32_t sub_cnt = g_cfg.num_workers / TT_Q38_DRAM_CHANNELS;
    const uint32_t rp = row_pitch(rows);
    const uint32_t eb = bf16_strip_bytes(rows);
    const uint32_t fb = f32_strip_bytes(rows);
    const bool row1 = (rows == 1u);

    // 1. BF16 Router [512, 2560] (4x K-split across 120w on row1!) OVERLAPPED with 8-ch striped shared_expert_gate!
    const bool striped_sg = (ld.shared_gate_w_addr & 1u) != 0u;
    const bool ksplit_rtr =
        (striped_sg && ld.router_mat.max_strips_per_w == 1u && g_cfg.num_workers >= 48u);
    uint32_t xs0 = 0u, xs1 = 0u;
    q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, xs0, xs1);
    if (striped_sg && xs1 > xs0) {
        const uint32_t max_s = (160u + g_cfg.num_workers - 1u) / g_cfg.num_workers;
        const uint32_t slot_b = ((max_s * 32u) + 63u) & ~63u;
        noc_read_chunked_async(dnoc, g_cfg.dram_coord, (ld.shared_gate_w_addr & ~63u) + g_cfg.dram_sub * slot_b,
                               TT_Q38_L1_NORM_W_ADDR, slot_b, ID_UNI, 0u);
    }
    const uint32_t rtr_part_stride = 32u * rows * 64u; // 2048 * rows <= 16384 B (4 parts = 65536 B < 96 KB Y_AUX!)
    if (ksplit_rtr) {
        run_local_mat_ksplit4(ld.router_mat, TT_Q38_L1_X_ACT_ADDR, TT_Q38_SCRATCH_Y_AUX, rtr_part_stride, rows);
    } else {
        (void)run_local_mat(ld.router_mat, TT_Q38_L1_X_ACT_ADDR, TT_Q38_SCRATCH_Y_LOCAL, true, rows);
    }

    if (striped_sg) {
        if (!ksplit_rtr) {
            uint32_t rs0 = 0u, rs1 = 0u;
            q38_strip_range(32u, g_cfg.worker_idx, g_cfg.num_workers, rs0, rs1);
            if (rs1 > rs0) {
                const uint32_t bytes = (rs1 - rs0) * fb;
                const uint32_t dst_addr = TT_Q38_SCRATCH_Y_AUX + rs0 * fb;
                if (g_cfg.worker_idx == 0u) {
                    auto *dp = (uint32_t *)dst_addr;
                    const auto *sp = (const uint32_t *)TT_Q38_SCRATCH_Y_LOCAL;
                    for (uint32_t i = 0u; i < bytes / 4u; ++i) {
                        dp[i] = sp[i];
                    }
                } else {
                    noc_write_posted_coord(dst_addr, TT_Q38_SCRATCH_Y_LOCAL, bytes);
                }
            }
        }
        if (xs1 > xs0) {
            noc_wait_id(dnoc, ID_UNI);
            FENCE();
        }
        const auto *sgw = (const uint16_t *)TT_Q38_L1_NORM_W_ADDR;
        const auto *x_t = (const uint16_t *)TT_Q38_L1_X_ACT_ADDR;
        float loc_sg[8] = {};
        for (uint32_t i = 0u; i < xs1 - xs0; ++i) {
            const uint32_t s = xs0 + i;
            const uint16_t *wptr = sgw + i * 16u;
            for (uint32_t r = 0u; r < rows; ++r) {
                const uint16_t *xp = x_t + (s * rp + r) * 16u;
                float acc = loc_sg[r];
                for (uint32_t l = 0u; l < 16u; ++l) {
                    acc += q38_bf16_to_f32(xp[l]) * q38_bf16_to_f32(wptr[l]);
                }
                loc_sg[r] = acc;
            }
        }
        auto *my_red = (float *)(TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 32u);
        for (uint32_t r = 0u; r < rows; ++r) {
            my_red[r] = loc_sg[r];
        }
        if (g_cfg.worker_idx != 0u) {
            noc_write_posted_coord(TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 32u,
                                   TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 32u, rows * 4u);
        }
        sync_chip();
        if (g_cfg.worker_idx == 0u) {
            if (ksplit_rtr) {
                sfpu_sum4_f32_to_f32(TT_Q38_SCRATCH_Y_AUX, rtr_part_stride, 4u,
                                     TT_Q38_SCRATCH_Y_AUX + 4u * rtr_part_stride, rows * 512u);
            }
            const auto *rl =
                (const float *)(ksplit_rtr ? (TT_Q38_SCRATCH_Y_AUX + 4u * rtr_part_stride) : TT_Q38_SCRATCH_Y_AUX);
            const uint32_t rl_rp = ksplit_rtr ? rows : rp;
            auto *ri = (MoeRouteInfo *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u);
            for (uint32_t r = 0u; r < rows; ++r) {
                float top_v[TT_Q38_TOP_K];
                uint32_t top_i[TT_Q38_TOP_K];
                for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                    top_v[k] = -1e30f;
                    top_i[k] = 0u;
                }
                for (uint32_t s = 0u; s < 32u; ++s) {
                    const float *sp = rl + (s * rl_rp + r) * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        const float v = sp[l];
                        if (v > top_v[TT_Q38_TOP_K - 1u]) {
                            const uint32_t e = s * 16u + l;
                            uint32_t pos = TT_Q38_TOP_K - 1u;
                            while (pos > 0u && v > top_v[pos - 1u]) {
                                top_v[pos] = top_v[pos - 1u];
                                top_i[pos] = top_i[pos - 1u];
                                --pos;
                            }
                            top_v[pos] = v;
                            top_i[pos] = e;
                        }
                    }
                }
                const float max_l = top_v[0];
                float top_sum = 0.0f;
                for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                    const float w = q38_expf(top_v[k] - max_l);
                    ri->top_experts[r][k] = top_i[k];
                    ri->top_weights[r][k] = w;
                    top_sum += w;
                }
                const float inv_top = q38_recipf(top_sum);
                for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                    ri->top_weights[r][k] = ri->top_weights[r][k] * inv_top;
                }
                float sg = 0.0f;
                for (uint32_t w = 0u; w < g_cfg.num_workers; ++w) {
                    sg += ((const float *)(TT_Q38_L1_REDUCE_ADDR + w * 32u))[r];
                }
                ri->sh_gate[r] = q38_sigmoid(sg);
            }
            if (out_top_exp) {
                for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                    out_top_exp[k] = ri->top_experts[0][k];
                }
            }
        }
    } else {
        gather_tiled_to_coord(32u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX, fb);
        if (g_cfg.worker_idx == 0u) {
            noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ld.shared_gate_w_addr, TT_Q38_L1_NORM_W_ADDR,
                          TT_Q38_DIM * 2u);
        }
        sync_chip_release_mcast(TT_Q38_L1_NORM_W_ADDR, TT_Q38_DIM * 2u);
        const auto *sgw = (const uint16_t *)TT_Q38_L1_NORM_W_ADDR;
        const auto *x_t = (const uint16_t *)TT_Q38_L1_X_ACT_ADDR;
        float loc_sg[8] = {};
        for (uint32_t i = 0u; i < xs1 - xs0; ++i) {
            const uint32_t s = xs0 + i;
            const uint16_t *wptr = sgw + s * 16u;
            for (uint32_t r = 0u; r < rows; ++r) {
                const uint16_t *xp = x_t + (s * rp + r) * 16u;
                float acc = loc_sg[r];
                for (uint32_t l = 0u; l < 16u; ++l) {
                    acc += q38_bf16_to_f32(xp[l]) * q38_bf16_to_f32(wptr[l]);
                }
                loc_sg[r] = acc;
            }
        }
        auto *my_red = (float *)(TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 32u);
        for (uint32_t r = 0u; r < rows; ++r) {
            my_red[r] = loc_sg[r];
        }
        if (g_cfg.worker_idx != 0u) {
            noc_write_posted_coord(TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 32u,
                                   TT_Q38_L1_REDUCE_ADDR + g_cfg.worker_idx * 32u, rows * 4u);
        }
        if (g_cfg.worker_idx == 0u) {
            const auto *rl = (const float *)TT_Q38_SCRATCH_Y_AUX;
            auto *ri = (MoeRouteInfo *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u);
            for (uint32_t r = 0u; r < rows; ++r) {
                float top_v[TT_Q38_TOP_K];
                uint32_t top_i[TT_Q38_TOP_K];
                for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                    top_v[k] = -1e30f;
                    top_i[k] = 0u;
                }
                for (uint32_t s = 0u; s < 32u; ++s) {
                    const float *sp = rl + (s * rp + r) * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        const float v = sp[l];
                        if (v > top_v[TT_Q38_TOP_K - 1u]) {
                            const uint32_t e = s * 16u + l;
                            uint32_t pos = TT_Q38_TOP_K - 1u;
                            while (pos > 0u && v > top_v[pos - 1u]) {
                                top_v[pos] = top_v[pos - 1u];
                                top_i[pos] = top_i[pos - 1u];
                                --pos;
                            }
                            top_v[pos] = v;
                            top_i[pos] = e;
                        }
                    }
                }
                const float max_l = top_v[0];
                float top_sum = 0.0f;
                for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                    const float w = q38_expf(top_v[k] - max_l);
                    ri->top_experts[r][k] = top_i[k];
                    ri->top_weights[r][k] = w;
                    top_sum += w;
                }
                const float inv_top = q38_recipf(top_sum);
                for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                    ri->top_weights[r][k] = ri->top_weights[r][k] * inv_top;
                }
            }
            if (out_top_exp) {
                for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                    out_top_exp[k] = ri->top_experts[0][k];
                }
            }
        }
        sync_chip();
        if (g_cfg.worker_idx == 0u) {
            auto *ri = (MoeRouteInfo *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u);
            for (uint32_t r = 0u; r < rows; ++r) {
                float sg = 0.0f;
                for (uint32_t w = 0u; w < g_cfg.num_workers; ++w) {
                    sg += ((const float *)(TT_Q38_L1_REDUCE_ADDR + w * 32u))[r];
                }
                ri->sh_gate[r] = q38_sigmoid(sg);
            }
        }
    }
    sync_chip_release_mcast(TT_Q38_L1_REDUCE_ADDR + 0x3C00u, sizeof(MoeRouteInfo));
    const uint32_t t_m1 = wall_clock();
    if (g_cfg.worker_idx == 0u) {
        g_sub_cyc[10] += t_m1 - t_m0;
    }

    const auto *ri = (const MoeRouteInfo *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u);
    const bool fused_sh_down = row1 && ((ld.sh_down.dram_addr & 1u) != 0u);

    if (fused_sh_down) {
        // Wave 5A Fast Path (row1 + interleaved sh_down):
        // Fuses sh_gate_up(20) + routed gate_up(200) -> 1 barrier; 110w SwiGLU -> 1 gather; sh_down+routed_down -> AG!
        const uint32_t t_mgu0 = wall_clock();
        uint32_t ss0 = 0u, ss1 = 0u;
        q38_strip_range(20u, g_cfg.worker_idx, g_cfg.num_workers, ss0, ss1);
        const uint32_t sh_cnt =
            run_local_mat(ld.sh_gate_up, TT_Q38_L1_X_ACT_ADDR, TT_Q38_SCRATCH_Y_LOCAL + 0x1000u, true, 1u);
        if (sh_cnt > 0u) {
            const uint32_t dst_addr = TT_Q38_SCRATCH_Y_AUX + (200u + ss0) * 64u;
            const uint32_t bytes = sh_cnt * 64u;
            if (g_cfg.worker_idx == 0u) {
                auto *dp = (uint32_t *)dst_addr;
                const auto *sp = (const uint32_t *)(TT_Q38_SCRATCH_Y_LOCAL + 0x1000u);
                for (uint32_t i = 0u; i < bytes / 4u; ++i) {
                    dp[i] = sp[i];
                }
            } else {
                noc_write_posted_coord(dst_addr, TT_Q38_SCRATCH_Y_LOCAL + 0x1000u, bytes);
            }
        }

        uint32_t gu_list[32];
        uint32_t gu_dram[32];
        uint32_t gu_cnt = 0u;
        uint32_t ch_seen = 0u;
        for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
            const uint32_t e = ri->top_experts[0][k];
            const uint32_t pair = e >> 1;
            const uint32_t half_s = (e & 1u) * 20u;
            for (uint32_t s = 0u; s < TT_Q38_MOE_GU_STRIPS; ++s) {
                const uint32_t gs = half_s + s;
                if ((gs & 7u) != g_cfg.dram_ch) {
                    continue;
                }
                if ((ch_seen++ % sub_cnt) != g_cfg.dram_sub) {
                    continue;
                }
                gu_list[gu_cnt] = k * TT_Q38_MOE_GU_STRIPS + s;
                gu_dram[gu_cnt] = ld.moe_gu_dram_addr + (pair * 5u + (gs >> 3)) * (TT_Q38_DIM * 9u);
                ++gu_cnt;
            }
        }
        if (gu_cnt > 0u) {
            constexpr uint32_t kGuSb = TT_Q38_DIM * 9u;
            mvmul_setup(TT_Q38_WFMT_BFP4, TT_Q38_DIM / 16u, TT_Q38_L1_X_ACT_ADDR, true, true);
            for (uint32_t i = 0u; i < 2u && i < gu_cnt; ++i) {
                const uint32_t slot = i & 1u;
                noc_read_chunked_async(dnoc, g_cfg.dram_coord, gu_dram[i],
                                       TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE, kGuSb, slot, 0u);
            }
            for (uint32_t i = 0u; i < gu_cnt; ++i) {
                const uint32_t slot = i & 1u;
                noc_wait_id(dnoc, slot);
                const uint32_t stage = TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE;
                const uint32_t naddr = (i + 2u < gu_cnt) ? gu_dram[i + 2u] : 0u;
                const uint32_t nbytes = (i + 2u < gu_cnt) ? kGuSb : 0u;
                const uint32_t out_i = TT_Q38_SCRATCH_Y_LOCAL + i * 64u;
                mvmul_one_strip<false, true>(stage, out_i, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP4, dnoc, naddr, nbytes,
                                             slot);
            }
            for (uint32_t i = 0u; i < gu_cnt; ++i) {
                const uint32_t src_row = TT_Q38_SCRATCH_Y_LOCAL + i * 64u;
                const uint32_t dst_addr = TT_Q38_SCRATCH_Y_AUX + gu_list[i] * 64u;
                if (g_cfg.worker_idx == 0u) {
                    auto *dp = (float *)dst_addr;
                    const auto *sp = (const float *)src_row;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        dp[l] = sp[l];
                    }
                } else {
                    noc_write_posted_coord(dst_addr, src_row, 64u);
                }
            }
        }
        sync_chip_mcast(TT_Q38_SCRATCH_Y_AUX, 220u * 64u);
        const uint32_t t_msw0 = wall_clock();
        if (g_cfg.worker_idx == 0u) {
            g_sub_cyc[12] += t_msw0 - t_mgu0;
        }

        // 110-worker parallel SwiGLU (0..99 routed, 100..109 shared * sh_gate)!
        {
            uint32_t es0 = 0u, es1 = 0u;
            q38_strip_range(110u, g_cfg.worker_idx, g_cfg.num_workers, es0, es1);
            const auto *gu_f = (const float *)TT_Q38_SCRATCH_Y_AUX;
            auto *eh_loc = (uint16_t *)TT_Q38_SCRATCH_Y_LOCAL;
            const float sg = ri->sh_gate[0];
            for (uint32_t i = 0u; i < es1 - es0; ++i) {
                const uint32_t idx = es0 + i;
                uint16_t *op = eh_loc + i * 16u;
                if (idx < 100u) {
                    const uint32_t k = idx / 10u;
                    const uint32_t s = idx - k * 10u;
                    const float *gp = gu_f + (k * 20u + s) * 16u;
                    const float *up = gu_f + (k * 20u + 10u + s) * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        op[l] = q38_f32_to_bf16(q38_silu(gp[l]) * up[l]);
                    }
                } else {
                    const uint32_t s = idx - 100u;
                    const float *gp = gu_f + (200u + s) * 16u;
                    const float *up = gu_f + (210u + s) * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        op[l] = q38_f32_to_bf16(q38_silu(gp[l]) * up[l] * sg);
                    }
                }
            }
            gather_tiled_to_coord(110u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_STATE, 32u, true);
        }
        const uint32_t t_mdn0 = wall_clock();
        if (g_cfg.worker_idx == 0u) {
            g_sub_cyc[13] += t_mdn0 - t_msw0;
        }

        // Fused sh_down + routed_down directly into coordinator's AG_BUF (zero 10KB mcast, zero extra barrier!).
        const uint32_t ag_bytes = ((TT_Q38_DIM * 4u) + 255u) & ~255u;
        const uint32_t my_ag_base = TT_Q38_L1_AG_BUF_ADDR + g_cfg.chip_idx * ag_bytes;
        uint32_t q0 = 0u, q1 = 0u;
        q38_strip_range(20u, g_cfg.dram_sub, sub_cnt, q0, q1);
        const uint32_t qcnt = q1 - q0;
        if (qcnt > 0u) {
            auto *acc_buf = (float *)(TT_Q38_SCRATCH_Y_LOCAL + 0x1000u);
            // 1) Shared down_proj BFP8 directly into acc_buf!
            const uint32_t sh_base = ld.sh_down.dram_addr & ~63u;
            const uint32_t sh_sb = ld.sh_down.strip_bytes;
            mvmul_setup(TT_Q38_WFMT_BFP8, TT_Q38_MOE_INTER_CHIP / 16u, TT_Q38_SCRATCH_STATE + 100u * 32u, true, true);
            for (uint32_t qi = 0u; qi < 2u && qi < qcnt; ++qi) {
                const uint32_t slot = qi & 1u;
                noc_read_chunked_async(dnoc, g_cfg.dram_coord, sh_base + (q0 + qi) * sh_sb,
                                       TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE, sh_sb, slot, 0u);
            }
            for (uint32_t qi = 0u; qi < qcnt; ++qi) {
                const uint32_t slot = qi & 1u;
                noc_wait_id(dnoc, slot);
                const uint32_t stage = TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE;
                const uint32_t naddr = (qi + 2u < qcnt) ? (sh_base + (q0 + qi + 2u) * sh_sb) : 0u;
                const uint32_t nbytes = (qi + 2u < qcnt) ? sh_sb : 0u;
                const uint32_t out_i = TT_Q38_SCRATCH_Y_LOCAL + 0x1000u + qi * 64u;
                if (g_bfp8_lofi) {
                    mvmul_one_strip<false, true>(stage, out_i, TT_Q38_MOE_INTER_CHIP / 16u, TT_Q38_WFMT_BFP8, dnoc,
                                                 naddr, nbytes, slot);
                } else {
                    mvmul_one_strip<true, true>(stage, out_i, TT_Q38_MOE_INTER_CHIP / 16u, TT_Q38_WFMT_BFP8, dnoc,
                                                naddr, nbytes, slot);
                }
            }

            // 2) 10 Routed BFP4 experts accumulated directly onto acc_buf!
            constexpr uint32_t kDnSb = (TT_Q38_MOE_INTER_CHIP * 9u + 63u) & ~63u; // 1472 B
            const uint32_t total_jobs = TT_Q38_TOP_K * qcnt;
            const auto job_dram = [&](uint32_t j) -> uint32_t {
                const uint32_t k = j / qcnt;
                const uint32_t qi = j - k * qcnt;
                return ld.moe_down_dram_addr + (ri->top_experts[0][k] * 20u + (q0 + qi)) * kDnSb;
            };
            mvmul_setup(TT_Q38_WFMT_BFP4, TT_Q38_MOE_INTER_CHIP / 16u, TT_Q38_SCRATCH_STATE, true, true);
            for (uint32_t j = 0u; j < 2u && j < total_jobs; ++j) {
                const uint32_t slot = j & 1u;
                noc_read_chunked_async(dnoc, g_cfg.dram_coord, job_dram(j),
                                       TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE, kDnSb, slot, 0u);
            }
            uint32_t cur_k = 0u;
            for (uint32_t j = 0u; j < total_jobs; ++j) {
                const uint32_t k = j / qcnt;
                const uint32_t qi = j - k * qcnt;
                if (k != cur_k) {
                    cur_k = k;
                    set_base_cfg(L1Base::Unpack1, TT_Q38_SCRATCH_STATE + k * 320u);
                    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack1) * 4u);
                }
                const uint32_t slot = j & 1u;
                noc_wait_id(dnoc, slot);
                const uint32_t stage = TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE;
                const uint32_t naddr = (j + 2u < total_jobs) ? job_dram(j + 2u) : 0u;
                const uint32_t nbytes = (j + 2u < total_jobs) ? kDnSb : 0u;
                mvmul_one_strip<false, true>(stage, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_MOE_INTER_CHIP / 16u,
                                             TT_Q38_WFMT_BFP4, dnoc, naddr, nbytes, slot);
                const float wt = ri->top_weights[0][k];
                const auto *y0 = (const float *)TT_Q38_SCRATCH_Y_LOCAL;
                float *ap = acc_buf + qi * 16u;
                for (uint32_t l = 0u; l < 16u; ++l) {
                    ap[l] += wt * y0[l];
                }
            }
            for (uint32_t qi = 0u; qi < qcnt; ++qi) {
                const uint32_t s = g_cfg.dram_ch + (q0 + qi) * 8u;
                const uint32_t dst_addr = my_ag_base + s * 64u;
                const uint32_t src_addr = TT_Q38_SCRATCH_Y_LOCAL + 0x1000u + qi * 64u;
                if (g_cfg.worker_idx == 0u) {
                    auto *dp = (float *)dst_addr;
                    const auto *sp = (const float *)src_addr;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        dp[l] = sp[l];
                    }
                } else {
                    noc_write_posted_coord(dst_addr, src_addr, 64u);
                }
            }
        }
        sync_chip();
        const uint32_t t_mar1 = wall_clock();
        if (inject_logit && g_h_res_f32_valid) {
            // Coordinator-owned H_RES_F32 path: zero mcast, zero extra barrier (next run_gr_read releases peers)!
            if (g_cfg.worker_idx == 0u) {
                g_sub_cyc[14] += t_mar1 - t_mdn0;
                ring_all_gather(ag_bytes);
                const float cf = 2.0f * q38_sigmoid(0.25f * inject_logit[0]);
                g_h_res_sum_sq = sfpu_sum4_gr_write_h_res(TT_Q38_L1_AG_BUF_ADDR, ag_bytes, g_cfg.num_chips,
                                                          TT_Q38_L1_H_RES_ADDR + 0x2000u, cf);
                g_sub_cyc[15] += wall_clock() - t_mar1;
            }
            return;
        }
        if (g_cfg.worker_idx == 0u) {
            g_sub_cyc[14] += t_mar1 - t_mdn0;
            ring_all_gather(ag_bytes);
            sfpu_sum4_f32_to_bf16(TT_Q38_L1_AG_BUF_ADDR, ag_bytes, g_cfg.num_chips,
                                  inject_logit ? TT_Q38_SCRATCH_Y_AUX : TT_Q38_L1_X_ACT_ADDR, TT_Q38_DIM);
        }
        if (inject_logit) {
            sync_chip_release_mcast(TT_Q38_SCRATCH_Y_AUX, TT_Q38_DIM * 2u);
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
        } else {
            sync_chip_release_mcast(TT_Q38_L1_X_ACT_ADDR, TT_Q38_DIM * 2u);
        }
        if (g_cfg.worker_idx == 0u) {
            g_sub_cyc[15] += wall_clock() - t_mar1;
        }
        return;
    }

    // 2. General path (rows > 1 or non-interleaved sh_down for synthetic tests):
    run_local_mat(ld.sh_gate_up, TT_Q38_L1_X_ACT_ADDR, TT_Q38_SCRATCH_Y_LOCAL, true, rows);
    gather_tiled_to_coord(20u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX, fb, true);

    {
        uint32_t ss0 = 0u, ss1 = 0u;
        q38_strip_range(10u, g_cfg.worker_idx, g_cfg.num_workers, ss0, ss1);
        const auto *gu = (const float *)TT_Q38_SCRATCH_Y_AUX;
        auto *sh_loc = (uint16_t *)TT_Q38_SCRATCH_Y_LOCAL;
        for (uint32_t i = 0u; i < ss1 - ss0; ++i) {
            const uint32_t s = ss0 + i;
            for (uint32_t r = 0u; r < rp; ++r) {
                uint16_t *op = sh_loc + (i * rp + r) * 16u;
                if (r >= rows) {
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        op[l] = 0u;
                    }
                    continue;
                }
                const float sg = ri->sh_gate[r];
                const float *gp = gu + (s * rp + r) * 16u;
                const float *up = gu + ((10u + s) * rp + r) * 16u;
                for (uint32_t l = 0u; l < 16u; ++l) {
                    op[l] = q38_f32_to_bf16(q38_silu(gp[l]) * up[l] * sg);
                }
            }
        }
        gather_tiled_to_coord(10u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_STATE, eb, true);
    }

    const bool local_sh_dn_multi = (!row1 && (ld.sh_down.dram_addr & 1u) != 0u);
    if (row1) {
        // Keep worker-local sh_down strips directly at SCRATCH_KV_BUF + 0x10000u (zero gather/barrier!).
        run_local_mat(ld.sh_down, TT_Q38_SCRATCH_STATE, TT_Q38_SCRATCH_KV_BUF + 0x10000u, true, 1u);
    } else if (local_sh_dn_multi) {
        // Keep worker-local channel-interleaved (ch + q*8) sh_down strips at SCRATCH_KV_BUF + 0x10000u (0 gather!)
        // so routed_down accumulates directly onto sh_down across all rows with zero 80KB gather or 10KB mcast!
        uint32_t q0 = 0u, q1 = 0u;
        q38_strip_range(20u, g_cfg.dram_sub, sub_cnt, q0, q1);
        const uint32_t qcnt = q1 - q0;
        if (qcnt > 0u) {
            const uint32_t sh_base = ld.sh_down.dram_addr & ~63u;
            const uint32_t sh_sb = ld.sh_down.strip_bytes;
            mvmul_setup(TT_Q38_WFMT_BFP8, TT_Q38_MOE_INTER_CHIP / 16u, TT_Q38_SCRATCH_STATE, true, false);
            for (uint32_t qi = 0u; qi < 2u && qi < qcnt; ++qi) {
                const uint32_t slot = qi & 1u;
                noc_read_chunked_async(dnoc, g_cfg.dram_coord, sh_base + (q0 + qi) * sh_sb,
                                       TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE, sh_sb, slot, 0u);
            }
            for (uint32_t qi = 0u; qi < qcnt; ++qi) {
                const uint32_t slot = qi & 1u;
                noc_wait_id(dnoc, slot);
                const uint32_t stage = TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE;
                const uint32_t naddr = (qi + 2u < qcnt) ? (sh_base + (q0 + qi + 2u) * sh_sb) : 0u;
                const uint32_t nbytes = (qi + 2u < qcnt) ? sh_sb : 0u;
                const uint32_t out_i = TT_Q38_SCRATCH_KV_BUF + 0x10000u + qi * fb;
                if (g_bfp8_lofi) {
                    mvmul_one_strip<false, false>(stage, out_i, TT_Q38_MOE_INTER_CHIP / 16u, TT_Q38_WFMT_BFP8, dnoc,
                                                  naddr, nbytes, slot);
                } else {
                    mvmul_one_strip<true, false>(stage, out_i, TT_Q38_MOE_INTER_CHIP / 16u, TT_Q38_WFMT_BFP8, dnoc,
                                                 naddr, nbytes, slot);
                }
            }
            FENCE();
        }
    } else {
        run_local_mat(ld.sh_down, TT_Q38_SCRATCH_STATE, TT_Q38_SCRATCH_Y_LOCAL, true, rows);
        gather_tiled_to_coord(160u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_KV_BUF, fb);
    }

    const uint32_t t_m2 = wall_clock();
    if (g_cfg.worker_idx == 0u) {
        g_sub_cyc[11] += t_m2 - t_m1;
    }

    // 3. Routed BFP4 experts: cross-row unique-expert grouping (4-row sub-batches) when local_sh_dn_multi!
    if (local_sh_dn_multi && g_cfg.num_workers >= 48u) {
        uint32_t q0 = 0u, q1 = 0u;
        q38_strip_range(20u, g_cfg.dram_sub, sub_cnt, q0, q1);
        const uint32_t qcnt = q1 - q0;
        for (uint32_t r0 = 0u; r0 < rows; r0 += 4u) {
            const uint32_t sub_r = (rows - r0 < 4u) ? (rows - r0) : 4u;
            uint32_t uniq_e[40];
            uint32_t n_uniq = 0u;
            for (uint32_t rl = 0u; rl < sub_r; ++rl) {
                for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                    const uint32_t e = ri->top_experts[r0 + rl][k];
                    bool seen = false;
                    for (uint32_t u = 0u; u < n_uniq; ++u) {
                        if (uniq_e[u] == e) {
                            seen = true;
                            break;
                        }
                    }
                    if (!seen) {
                        uniq_e[n_uniq++] = e;
                    }
                }
            }
            // 3a. Unique-expert gate_up: 1 DRAM read per unique expert computes ALL rows simultaneously!
            uint32_t gu_u[32];
            uint32_t gu_s[32];
            uint32_t gu_dram[32];
            uint32_t gu_cnt = 0u;
            uint32_t ch_seen = 0u;
            for (uint32_t u = 0u; u < n_uniq; ++u) {
                const uint32_t e = uniq_e[u];
                const uint32_t pair = e >> 1;
                const uint32_t half_s = (e & 1u) * 20u;
                for (uint32_t s = 0u; s < TT_Q38_MOE_GU_STRIPS; ++s) {
                    const uint32_t gs = half_s + s;
                    if ((gs & 7u) != g_cfg.dram_ch) {
                        continue;
                    }
                    if ((ch_seen++ % sub_cnt) != g_cfg.dram_sub) {
                        continue;
                    }
                    gu_u[gu_cnt] = u;
                    gu_s[gu_cnt] = s;
                    gu_dram[gu_cnt] = ld.moe_gu_dram_addr + (pair * 5u + (gs >> 3)) * (TT_Q38_DIM * 9u);
                    ++gu_cnt;
                }
            }
            if (gu_cnt > 0u) {
                constexpr uint32_t kGuSb = TT_Q38_DIM * 9u;
                mvmul_setup(TT_Q38_WFMT_BFP4, TT_Q38_DIM / 16u, TT_Q38_L1_X_ACT_ADDR, true, false);
                for (uint32_t i = 0u; i < 2u && i < gu_cnt; ++i) {
                    const uint32_t slot = i & 1u;
                    noc_read_chunked_async(dnoc, g_cfg.dram_coord, gu_dram[i],
                                           TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE, kGuSb, slot, 0u);
                }
                for (uint32_t i = 0u; i < gu_cnt; ++i) {
                    const uint32_t slot = i & 1u;
                    noc_wait_id(dnoc, slot);
                    const uint32_t stage = TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE;
                    const uint32_t naddr = (i + 2u < gu_cnt) ? gu_dram[i + 2u] : 0u;
                    const uint32_t nbytes = (i + 2u < gu_cnt) ? kGuSb : 0u;
                    const uint32_t out_i = TT_Q38_SCRATCH_Y_LOCAL + i * 512u;
                    mvmul_one_strip<false, false>(stage, out_i, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP4, dnoc, naddr, nbytes,
                                                  slot);
                }
                FENCE();
                for (uint32_t i = 0u; i < gu_cnt; ++i) {
                    const uint32_t e = uniq_e[gu_u[i]];
                    const uint32_t s = gu_s[i];
                    for (uint32_t rl = 0u; rl < sub_r; ++rl) {
                        for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                            if (ri->top_experts[r0 + rl][k] != e) {
                                continue;
                            }
                            const uint32_t src_row = TT_Q38_SCRATCH_Y_LOCAL + i * 512u + (r0 + rl) * 64u;
                            const uint32_t dst_addr =
                                TT_Q38_SCRATCH_Y_AUX + ((rl * TT_Q38_TOP_K + k) * 20u + s) * 64u;
                            if (g_cfg.worker_idx == 0u) {
                                auto *dp = (float *)dst_addr;
                                const auto *sp = (const float *)src_row;
                                for (uint32_t l = 0u; l < 16u; ++l) {
                                    dp[l] = sp[l];
                                }
                            } else {
                                noc_write_posted_coord(dst_addr, src_row, 64u);
                            }
                        }
                    }
                }
            }
            sync_chip_mcast(TT_Q38_SCRATCH_Y_AUX, sub_r * TT_Q38_TOP_K * 20u * 64u);

            // 3b. Parallel SwiGLU over all sub_r * 100 strips in 1 pass!
            {
                const uint32_t n_swi = sub_r * TT_Q38_TOP_K * 10u;
                uint32_t es0 = 0u, es1 = 0u;
                q38_strip_range(n_swi, g_cfg.worker_idx, g_cfg.num_workers, es0, es1);
                const auto *gu_f = (const float *)TT_Q38_SCRATCH_Y_AUX;
                auto *eh_loc = (uint16_t *)TT_Q38_SCRATCH_Y_LOCAL;
                for (uint32_t i = 0u; i < es1 - es0; ++i) {
                    const uint32_t idx = es0 + i;
                    const uint32_t rk = idx / 10u;
                    const uint32_t s = idx - rk * 10u;
                    const float *gp = gu_f + (rk * 20u + s) * 16u;
                    const float *up = gu_f + (rk * 20u + 10u + s) * 16u;
                    uint16_t *op = eh_loc + i * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        op[l] = q38_f32_to_bf16(q38_silu(gp[l]) * up[l]);
                    }
                }
                gather_tiled_to_coord(n_swi, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_STATE, 32u, true);
            }

            // 3c. Flattened cross-expert pipelined down_proj (1 mvmul_setup, j+2 cross-expert DRAM prefetch!).
            if (qcnt > 0u) {
                constexpr uint32_t kDnSb = (TT_Q38_MOE_INTER_CHIP * 9u + 63u) & ~63u; // 1472 B
                auto *sh_acc = (float *)(TT_Q38_SCRATCH_KV_BUF + 0x10000u);
                const uint32_t total_rk = sub_r * TT_Q38_TOP_K;
                const uint32_t total_jobs = total_rk * qcnt;
                const auto job_dram = [&](uint32_t j) -> uint32_t {
                    const uint32_t rk = j / qcnt;
                    const uint32_t qi = j - rk * qcnt;
                    const uint32_t rl = rk / TT_Q38_TOP_K;
                    const uint32_t k = rk - rl * TT_Q38_TOP_K;
                    return ld.moe_down_dram_addr + (ri->top_experts[r0 + rl][k] * 20u + (q0 + qi)) * kDnSb;
                };
                mvmul_setup(TT_Q38_WFMT_BFP4, TT_Q38_MOE_INTER_CHIP / 16u, TT_Q38_SCRATCH_STATE, true, true);
                for (uint32_t j = 0u; j < 2u && j < total_jobs; ++j) {
                    const uint32_t slot = j & 1u;
                    noc_read_chunked_async(dnoc, g_cfg.dram_coord, job_dram(j),
                                           TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE, kDnSb, slot, 0u);
                }
                uint32_t cur_rk = 0u;
                for (uint32_t j = 0u; j < total_jobs; ++j) {
                    const uint32_t rk = j / qcnt;
                    const uint32_t qi = j - rk * qcnt;
                    if (rk != cur_rk) {
                        cur_rk = rk;
                        set_base_cfg(L1Base::Unpack1, TT_Q38_SCRATCH_STATE + rk * 320u);
                        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack1) * 4u);
                    }
                    const uint32_t slot = j & 1u;
                    noc_wait_id(dnoc, slot);
                    const uint32_t stage = TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE;
                    const uint32_t naddr = (j + 2u < total_jobs) ? job_dram(j + 2u) : 0u;
                    const uint32_t nbytes = (j + 2u < total_jobs) ? kDnSb : 0u;
                    mvmul_one_strip<false, true>(stage, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_MOE_INTER_CHIP / 16u,
                                                 TT_Q38_WFMT_BFP4, dnoc, naddr, nbytes, slot);
                    const uint32_t rl = rk / TT_Q38_TOP_K;
                    const uint32_t k = rk - rl * TT_Q38_TOP_K;
                    const float wt = ri->top_weights[r0 + rl][k];
                    const auto *y0 = (const float *)TT_Q38_SCRATCH_Y_LOCAL;
                    float *dp = sh_acc + (qi * 8u + r0 + rl) * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        dp[l] += wt * y0[l];
                    }
                }
            }
        }
    } else for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t t_mgu0 = wall_clock();
        uint32_t gu_list[32];
        uint32_t gu_dram[32];
        uint32_t gu_cnt = 0u;
        uint32_t ch_seen = 0u;
        for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
            const uint32_t e = ri->top_experts[r][k];
            const uint32_t pair = e >> 1;
            const uint32_t half_s = (e & 1u) * 20u;
            for (uint32_t s = 0u; s < TT_Q38_MOE_GU_STRIPS; ++s) {
                const uint32_t gs = half_s + s;
                if ((gs & 7u) != g_cfg.dram_ch) {
                    continue;
                }
                if ((ch_seen++ % sub_cnt) != g_cfg.dram_sub) {
                    continue;
                }
                gu_list[gu_cnt] = k * TT_Q38_MOE_GU_STRIPS + s;
                gu_dram[gu_cnt] = ld.moe_gu_dram_addr + (pair * 5u + (gs >> 3)) * (TT_Q38_DIM * 9u);
                ++gu_cnt;
            }
        }

        if (gu_cnt > 0u) {
            constexpr uint32_t kGuSb = TT_Q38_DIM * 9u;
            mvmul_setup(TT_Q38_WFMT_BFP4, TT_Q38_DIM / 16u, TT_Q38_L1_X_ACT_ADDR, true, row1);
            for (uint32_t i = 0u; i < 2u && i < gu_cnt; ++i) {
                const uint32_t slot = i & 1u;
                noc_read_chunked_async(dnoc, g_cfg.dram_coord, gu_dram[i],
                                       TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE, kGuSb, slot, 0u);
            }
            for (uint32_t i = 0u; i < gu_cnt; ++i) {
                const uint32_t slot = i & 1u;
                noc_wait_id(dnoc, slot);
                const uint32_t stage = TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE;
                const uint32_t naddr = (i + 2u < gu_cnt) ? gu_dram[i + 2u] : 0u;
                const uint32_t nbytes = (i + 2u < gu_cnt) ? kGuSb : 0u;
                const uint32_t out_i = TT_Q38_SCRATCH_Y_LOCAL + i * fb;
                if (row1) {
                    mvmul_one_strip<false, true>(stage, out_i, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP4, dnoc, naddr, nbytes,
                                                 slot);
                } else {
                    mvmul_one_strip<false, false>(stage, out_i, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP4, dnoc, naddr, nbytes,
                                                  slot);
                }
            }
            for (uint32_t i = 0u; i < gu_cnt; ++i) {
                const uint32_t src_row = TT_Q38_SCRATCH_Y_LOCAL + i * fb + (row1 ? 0u : r * 64u);
                const uint32_t dst_addr = TT_Q38_SCRATCH_Y_AUX + gu_list[i] * 64u;
                if (g_cfg.worker_idx == 0u) {
                    auto *dp = (float *)dst_addr;
                    const auto *sp = (const float *)src_row;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        dp[l] = sp[l];
                    }
                } else {
                    noc_write_posted_coord(dst_addr, src_row, 64u);
                }
            }
        }
        sync_chip_mcast(TT_Q38_SCRATCH_Y_AUX, TT_Q38_TOP_K * 20u * 64u);
        const uint32_t t_msw0 = wall_clock();
        if (g_cfg.worker_idx == 0u) {
            g_sub_cyc[12] += t_msw0 - t_mgu0;
        }

        // 3b. 100-worker parallel SwiGLU over 10 experts x 10 strips = 100 strips!
        {
            uint32_t es0 = 0u, es1 = 0u;
            q38_strip_range(TT_Q38_TOP_K * 10u, g_cfg.worker_idx, g_cfg.num_workers, es0, es1);
            const auto *gu_f = (const float *)TT_Q38_SCRATCH_Y_AUX;
            auto *eh_loc = (uint16_t *)TT_Q38_SCRATCH_Y_LOCAL;
            for (uint32_t i = 0u; i < es1 - es0; ++i) {
                const uint32_t idx = es0 + i;
                const uint32_t k = idx / 10u;
                const uint32_t s = idx - k * 10u;
                const float *gp = gu_f + (k * 20u + s) * 16u;
                const float *up = gu_f + (k * 20u + 10u + s) * 16u;
                uint16_t *op = eh_loc + i * 16u;
                for (uint32_t l = 0u; l < 16u; ++l) {
                    op[l] = q38_f32_to_bf16(q38_silu(gp[l]) * up[l]);
                }
            }
            gather_tiled_to_coord(TT_Q38_TOP_K * 10u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_STATE, 32u, true);
        }
        const uint32_t t_mdn0 = wall_clock();
        if (g_cfg.worker_idx == 0u) {
            g_sub_cyc[13] += t_mdn0 - t_msw0;
        }

        // 3c. Flattened cross-expert pipelined down_proj: ALWAYS uses row1 flat 320 B input (1 mvmul_setup total!).
        uint32_t q0 = 0u, q1 = 0u;
        q38_strip_range(20u, g_cfg.dram_sub, sub_cnt, q0, q1);
        const uint32_t qcnt = q1 - q0;
        if (qcnt > 0u) {
            constexpr uint32_t kDnSb = (TT_Q38_MOE_INTER_CHIP * 9u + 63u) & ~63u; // 1472 B
            const uint32_t total_jobs = TT_Q38_TOP_K * qcnt;
            auto *acc_buf = (float *)(TT_Q38_SCRATCH_Y_LOCAL + 0x1000u);
            for (uint32_t i = 0u; i < qcnt * 16u; ++i) {
                acc_buf[i] = 0.0f;
            }
            const auto job_dram = [&](uint32_t j) -> uint32_t {
                const uint32_t k = j / qcnt;
                const uint32_t qi = j - k * qcnt;
                return ld.moe_down_dram_addr + (ri->top_experts[r][k] * 20u + (q0 + qi)) * kDnSb;
            };
            mvmul_setup(TT_Q38_WFMT_BFP4, TT_Q38_MOE_INTER_CHIP / 16u, TT_Q38_SCRATCH_STATE, true, true);
            for (uint32_t j = 0u; j < 2u && j < total_jobs; ++j) {
                const uint32_t slot = j & 1u;
                noc_read_chunked_async(dnoc, g_cfg.dram_coord, job_dram(j),
                                       TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE, kDnSb, slot, 0u);
            }
            uint32_t cur_k = 0u;
            for (uint32_t j = 0u; j < total_jobs; ++j) {
                const uint32_t k = j / qcnt;
                const uint32_t qi = j - k * qcnt;
                if (k != cur_k) {
                    cur_k = k;
                    set_base_cfg(L1Base::Unpack1, TT_Q38_SCRATCH_STATE + k * 320u);
                    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack1) * 4u);
                }
                const uint32_t slot = j & 1u;
                noc_wait_id(dnoc, slot);
                const uint32_t stage = TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE;
                const uint32_t naddr = (j + 2u < total_jobs) ? job_dram(j + 2u) : 0u;
                const uint32_t nbytes = (j + 2u < total_jobs) ? kDnSb : 0u;
                mvmul_one_strip<false, true>(stage, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_MOE_INTER_CHIP / 16u,
                                             TT_Q38_WFMT_BFP4, dnoc, naddr, nbytes, slot);
                const float wt = ri->top_weights[r][k];
                const auto *y0 = (const float *)TT_Q38_SCRATCH_Y_LOCAL;
                float *ap = acc_buf + qi * 16u;
                for (uint32_t l = 0u; l < 16u; ++l) {
                    ap[l] += wt * y0[l];
                }
            }
            if (local_sh_dn_multi) {
                // Accumulate routed_down directly onto worker-local sh_down[qi][r] (0 gather, 0 mcast, 0 barrier!).
                auto *sh_acc = (float *)(TT_Q38_SCRATCH_KV_BUF + 0x10000u);
                for (uint32_t qi = 0u; qi < qcnt; ++qi) {
                    float *dp = sh_acc + (qi * 8u + r) * 16u;
                    const float *sp = acc_buf + qi * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        dp[l] += sp[l];
                    }
                }
            } else {
                for (uint32_t qi = 0u; qi < qcnt; ++qi) {
                    const uint32_t s = g_cfg.dram_ch + (q0 + qi) * 8u;
                    const uint32_t dst_addr = TT_Q38_SCRATCH_Y_AUX + s * 64u;
                    const uint32_t src_addr = TT_Q38_SCRATCH_Y_LOCAL + 0x1000u + qi * 64u;
                    if (g_cfg.worker_idx == 0u) {
                        auto *dp = (float *)dst_addr;
                        const auto *sp = (const float *)src_addr;
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            dp[l] = sp[l];
                        }
                    } else {
                        noc_write_posted_coord(dst_addr, src_addr, 64u);
                    }
                }
            }
        }
        if (local_sh_dn_multi) {
            if (g_cfg.worker_idx == 0u) {
                g_sub_cyc[14] += wall_clock() - t_mdn0;
            }
            continue;
        }
        sync_chip_mcast(TT_Q38_SCRATCH_Y_AUX, 160u * 64u);
        if (g_cfg.worker_idx == 0u) {
            g_sub_cyc[14] += wall_clock() - t_mdn0;
        }

        // Parallel 120-worker add: sh_down[s] + routed_down[s] directly into coordinator AG_BUF (zero coord loop!).
        if (row1) {
            uint32_t s0 = 0u, s1 = 0u;
            q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
            const auto *sh_loc = (const float *)(TT_Q38_SCRATCH_KV_BUF + 0x10000u);
            const auto *rt_all = (const float *)TT_Q38_SCRATCH_Y_AUX;
            auto *sum_loc = (float *)TT_Q38_SCRATCH_Y_LOCAL;
            for (uint32_t i = 0u; i < s1 - s0; ++i) {
                const uint32_t s = s0 + i;
                const float *sp = sh_loc + i * 16u;
                const float *rp_f = rt_all + s * 16u;
                float *dp = sum_loc + i * 16u;
                for (uint32_t l = 0u; l < 16u; ++l) {
                    dp[l] = sp[l] + rp_f[l];
                }
            }
        } else {
            if (g_cfg.worker_idx == 0u) {
                auto *sh_acc = (float *)TT_Q38_SCRATCH_KV_BUF;
                const auto *rt_row = (const float *)TT_Q38_SCRATCH_Y_AUX;
                for (uint32_t s = 0u; s < 160u; ++s) {
                    float *dp = sh_acc + (s * rp + r) * 16u;
                    const float *sp = rt_row + s * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        dp[l] += sp[l];
                    }
                }
            }
            sync_chip();
        }
    }

    // 4. Parallel 120w ERISC1 all-reduce (+ fused GR Write if inject_logit != nullptr)!
    if (row1) {
        const uint32_t t_mar1 = wall_clock();
        if (inject_logit) {
            allreduce_and_gr_write(1u, TT_Q38_SCRATCH_Y_LOCAL, inject_logit, true);
        } else {
            allreduce_vec_tiled(160u, 1u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_L1_X_ACT_ADDR, true);
        }
        if (g_cfg.worker_idx == 0u) {
            g_sub_cyc[15] += wall_clock() - t_mar1;
        }
        return;
    }

    const uint32_t ag_bytes = rows * TT_Q38_DIM * 4u;
    if (local_sh_dn_multi) {
        // Zero-transpose strip-major [160][rows][16] FP32 gather directly into AG_BUF -> SFPU sum4 -> compact BF16!
        const uint32_t my_ag_base = TT_Q38_L1_AG_BUF_ADDR + g_cfg.chip_idx * ag_bytes;
        uint32_t q0 = 0u, q1 = 0u;
        q38_strip_range(20u, g_cfg.dram_sub, sub_cnt, q0, q1);
        const uint32_t qcnt = q1 - q0;
        const auto *sh_acc = (const float *)(TT_Q38_SCRATCH_KV_BUF + 0x10000u);
        auto *pack_buf = (float *)TT_Q38_SCRATCH_Y_LOCAL;
        const uint32_t strip_b = rows * 64u;
        for (uint32_t qi = 0u; qi < qcnt; ++qi) {
            const uint32_t s = g_cfg.dram_ch + (q0 + qi) * 8u;
            const uint32_t dst_addr = my_ag_base + s * strip_b;
            const uint32_t src_addr = TT_Q38_SCRATCH_Y_LOCAL + qi * strip_b;
            float *dp_loc = pack_buf + qi * rows * 16u;
            for (uint32_t r = 0u; r < rows; ++r) {
                const float *sr = sh_acc + (qi * 8u + r) * 16u;
                float *dr = dp_loc + r * 16u;
                for (uint32_t l = 0u; l < 16u; ++l) {
                    dr[l] = sr[l];
                }
            }
            if (g_cfg.worker_idx == 0u) {
                auto *dp = (uint32_t *)dst_addr;
                const auto *sp = (const uint32_t *)src_addr;
                for (uint32_t i = 0u; i < strip_b / 4u; ++i) {
                    dp[i] = sp[i];
                }
            } else {
                noc_write_posted_coord(dst_addr, src_addr, strip_b);
            }
        }
        sync_chip();
        if (g_cfg.worker_idx == 0u) {
            ring_all_gather(ag_bytes);
            sfpu_sum4_f32_to_bf16(TT_Q38_L1_AG_BUF_ADDR, ag_bytes, g_cfg.num_chips,
                                  (rows == 8u && !inject_logit) ? TT_Q38_L1_X_ACT_ADDR : TT_Q38_SCRATCH_Y_AUX,
                                  rows * TT_Q38_DIM);
        }
        if (inject_logit) {
            sync_chip_release_mcast(TT_Q38_SCRATCH_Y_AUX, rows * TT_Q38_DIM * 2u);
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
        }
        if (rows == 8u) {
            sync_chip_release_mcast(TT_Q38_L1_X_ACT_ADDR, 160u * 256u);
            return;
        }
        sync_chip_release_mcast(TT_Q38_SCRATCH_Y_AUX, rows * TT_Q38_DIM * 2u);
        uint32_t s0 = 0u, s1 = 0u;
        q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
        const auto *in_b = (const uint16_t *)TT_Q38_SCRATCH_Y_AUX;
        auto *loc_out = (uint16_t *)TT_Q38_SCRATCH_Y_LOCAL;
        for (uint32_t i = 0u; i < s1 - s0; ++i) {
            const uint32_t s = s0 + i;
            for (uint32_t r = 0u; r < 8u; ++r) {
                uint16_t *op = loc_out + (i * 8u + r) * 16u;
                if (r >= rows) {
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        op[l] = 0u;
                    }
                } else {
                    const uint16_t *sp = in_b + (s * rows + r) * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        op[l] = sp[l];
                    }
                }
            }
        }
        gather_tiled_to_coord(160u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_L1_X_ACT_ADDR, 256u, true);
        return;
    }

    if (g_cfg.worker_idx == 0u) {
        auto *my_ag = (float *)(TT_Q38_L1_AG_BUF_ADDR + g_cfg.chip_idx * ag_bytes);
        const auto *tot = (const float *)TT_Q38_SCRATCH_KV_BUF;
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t s = 0u; s < 160u; ++s) {
                const float *sp = tot + (s * 8u + r) * 16u;
                float *dp = my_ag + r * TT_Q38_DIM + s * 16u;
                for (uint32_t l = 0u; l < 16u; ++l) {
                    dp[l] = sp[l];
                }
            }
        }
        ring_all_gather(ag_bytes);
        mcast_all_workers(TT_Q38_L1_AG_BUF_ADDR, g_cfg.num_chips * ag_bytes);
    }
    sync_chip();

    uint32_t s0 = 0u, s1 = 0u;
    q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
    auto *loc_out = (uint16_t *)TT_Q38_SCRATCH_Y_LOCAL;
    for (uint32_t i = 0u; i < s1 - s0; ++i) {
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
                const uint32_t idx = r * TT_Q38_DIM + s * 16u + l;
                for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
                    acc += ((const float *)(TT_Q38_L1_AG_BUF_ADDR + c * ag_bytes))[idx];
                }
                op[l] = q38_f32_to_bf16(acc);
            }
        }
    }
    gather_tiled_to_coord(160u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_L1_X_ACT_ADDR, eb);
    if (g_cfg.worker_idx == 0u) {
        mcast_all_workers(TT_Q38_L1_X_ACT_ADDR, 160u * eb);
    }
    sync_chip();
    if (inject_logit) {
        run_gr_write(TT_Q38_L1_X_ACT_ADDR, inject_logit, rows, false);
    }
}

static inline void run_moe_layer(const Qwen38LayerDesc &ld, uint32_t rows, uint32_t out_top_exp[TT_Q38_TOP_K]) {
    float inj[8] = {};
    run_gr_read(ld.mlp_gr, rows, inj);
    run_moe_core(ld, rows, out_top_exp, inj);
}

} // namespace q38fw
