// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Autonomous unified TP4 Qwen3.8-Flash-Next (qwen4_exp) 480-core Blackhole QB2 firmware.
#include "qwen38_brisc_gdn.h"
#include "qwen38_brisc_head.h"
#include "qwen38_brisc_moe.h"
#include "qwen38_brisc_qsa.h"
#include "qwen38_brisc_mtp.h"

extern "C" void *memset(void *dst, int v, size_t n) {
    auto *p = (uint8_t *)dst;
    const uint8_t b = uint8_t(v);
    if ((((uintptr_t)p) & 3u) == 0u && n >= 16u) {
        const uint32_t w = uint32_t(b) | (uint32_t(b) << 8) | (uint32_t(b) << 16) | (uint32_t(b) << 24);
        auto *wp = (uint32_t *)p;
        while (n >= 16u) {
            wp[0] = w;
            wp[1] = w;
            wp[2] = w;
            wp[3] = w;
            wp += 4;
            n -= 16u;
        }
        while (n >= 4u) {
            *wp++ = w;
            n -= 4u;
        }
        p = (uint8_t *)wp;
    }
    for (size_t i = 0u; i < n; ++i) {
        p[i] = b;
    }
    return dst;
}

extern "C" void *memcpy(void *dst, const void *src, size_t n) {
    auto *d = (uint8_t *)dst;
    const auto *s = (const uint8_t *)src;
    if (((((uintptr_t)d) | ((uintptr_t)s)) & 3u) == 0u && n >= 16u) {
        auto *wd = (uint32_t *)d;
        const auto *ws = (const uint32_t *)s;
        while (n >= 16u) {
            const uint32_t v0 = ws[0];
            const uint32_t v1 = ws[1];
            const uint32_t v2 = ws[2];
            const uint32_t v3 = ws[3];
            wd[0] = v0;
            wd[1] = v1;
            wd[2] = v2;
            wd[3] = v3;
            wd += 4;
            ws += 4;
            n -= 16u;
        }
        while (n >= 4u) {
            *wd++ = *ws++;
            n -= 4u;
        }
        d = (uint8_t *)wd;
        s = (const uint8_t *)ws;
    }
    for (size_t i = 0u; i < n; ++i) {
        d[i] = s[i];
    }
    return dst;
}

namespace q38fw {

static constexpr uint32_t kLayersBytes = TT_Q38_TOTAL_LAYERS * sizeof(Qwen38LayerDesc);
static constexpr uint32_t kGlobalOff = (kLayersBytes + 63u) & ~63u;
static constexpr uint32_t kPleOff = (kGlobalOff + sizeof(Qwen38GlobalDesc) + 63u) & ~63u;
static_assert(kPleOff + sizeof(Qwen38PleDesc) <= 0x17000u);

static inline const Qwen38LayerDesc &layer_desc(uint32_t l) {
    return ((const Qwen38LayerDesc *)TT_Q38_L1_LAYERS_ADDR)[l];
}

static inline const Qwen38GlobalDesc &global_desc() {
    return *(const Qwen38GlobalDesc *)(TT_Q38_L1_LAYERS_ADDR + kGlobalOff);
}

static inline const Qwen38PleDesc &ple_desc() {
    return *(const Qwen38PleDesc *)(TT_Q38_L1_LAYERS_ADDR + kPleOff);
}

static inline void load_descriptors_from_dram() {
    if (g_cfg.worker_idx == 0u) {
        if (g_cfg.layers_dram_addr != 0u) {
            noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], g_cfg.layers_dram_addr, TT_Q38_L1_LAYERS_ADDR,
                          (kLayersBytes + 63u) & ~63u);
        }
        if (g_cfg.global_dram_addr != 0u) {
            noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], g_cfg.global_dram_addr,
                          TT_Q38_L1_LAYERS_ADDR + kGlobalOff, (sizeof(Qwen38GlobalDesc) + 63u) & ~63u);
        }
        if (g_cfg.ple_dram_addr != 0u) {
            noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], g_cfg.ple_dram_addr, TT_Q38_L1_LAYERS_ADDR + kPleOff,
                          (sizeof(Qwen38PleDesc) + 63u) & ~63u);
        }
        mcast_all_workers(TT_Q38_L1_LAYERS_ADDR, (kPleOff + sizeof(Qwen38PleDesc) + 63u) & ~63u);
    }
    sync_chip();
}

static inline float compute_tiled_rms(uint32_t l1_addr, uint32_t rows) {
    const auto *p = (const uint16_t *)l1_addr;
    const uint32_t rp = row_pitch(rows);
    float sq = 0.0f;
    for (uint32_t s = 0u; s < 160u; ++s) {
        const uint16_t *sp = p + s * rp * 16u; // row 0
        for (uint32_t l = 0u; l < 16u; ++l) {
            const float v = q38_bf16_to_f32(sp[l]);
            sq += v * v;
        }
    }
    return q38_sqrtf(sq * (1.0f / float(TT_Q38_DIM)));
}

static void dispatch_cmd(const Qwen38Cmd &cmd, volatile Qwen38Status &st) {
    const uint32_t t0 = wall_clock();
    const uint32_t rows = (cmd.rows > 0u && cmd.rows <= TT_Q38_MAX_ROWS) ? cmd.rows : 1u;
    const uint32_t eb = bf16_strip_bytes(rows);
    const uint32_t fb = f32_strip_bytes(rows);
    const bool use_bfp4_kv = (cmd.flags & TT_Q38_FLAG_KV_BFP4) != 0u;
    const bool dump_logits = (cmd.flags & TT_Q38_FLAG_DUMP_LOGITS) != 0u;
    g_bfp8_lofi = (cmd.flags & TT_Q38_FLAG_BFP8_LOFI) != 0u;
    g_ag_bf16 = (cmd.flags & TT_Q38_FLAG_AG_BF16) != 0u;
    g_save_ckpt = (cmd.flags & TT_Q38_FLAG_SAVE_CKPT) != 0u;
    g_batched = (cmd.flags & TT_Q38_FLAG_BATCHED) != 0u;
    for (uint32_t r = 0u; r < TT_Q38_MAX_ROWS; ++r) {
        g_batch_pos[r] = g_batched ? cmd.batch_pos[r] : (cmd.pos + r);
        g_batch_slot[r] = g_batched ? cmd.batch_slot[r] : 0u;
    }
    g_h_res_f32_valid = false;

    if (cmd.flags & TT_Q38_FLAG_RELOAD_DESC) {
        load_descriptors_from_dram();
    }

    if (g_cfg.worker_idx == 0u) {
        for (uint32_t i = 0u; i < 8u; ++i) {
            st.stage_cycles[i] = 0u;
        }
        for (uint32_t i = 0u; i < 16u; ++i) {
            g_sub_cyc[i] = 0u;
        }
        st.qsa_selected_blocks = 0u;
    }

    if (cmd.op == TT_Q38_OP_MATVEC_TEST) {
        if (g_cfg.worker_idx == 0u) {
            mcast_all_workers(TT_Q38_L1_X_ACT_ADDR, (cmd.test_cols / 16u) * eb);
        }
        sync_chip();
        Qwen38MatDesc mat{};
        mat.dram_addr = cmd.test_dram_addr;
        mat.cols = cmd.test_cols;
        mat.total_strips = cmd.test_strips;
        mat.wfmt = cmd.test_wfmt;
        mat.strip_bytes = cmd.test_strip_bytes;
        mat.max_strips_per_w = cmd.test_max_strips_per_w;
        run_local_mat(mat, TT_Q38_L1_X_ACT_ADDR, TT_Q38_SCRATCH_Y_LOCAL, true, rows);
        gather_tiled_to_coord(mat.total_strips, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX, fb);
    } else if (cmd.op == TT_Q38_OP_GR_TEST) {
        if (g_cfg.worker_idx == 0u) {
            mcast_all_workers(TT_Q38_L1_H_RES_ADDR, 160u * eb);
        }
        sync_chip();
        float inj[8] = {};
        const Qwen38LayerDesc &ld = layer_desc(cmd.layer_start);
        run_gr_read(ld.attn_gr, rows, inj);
        run_gr_write(TT_Q38_L1_X_ACT_ADDR, inj, rows, true);
    } else if (cmd.op == TT_Q38_OP_GDN_TEST) {
        if (g_cfg.worker_idx == 0u) {
            mcast_all_workers(TT_Q38_L1_X_ACT_ADDR, 160u * eb);
        }
        sync_chip();
        run_gdn_test(layer_desc(cmd.layer_start), rows);
    } else if (cmd.op == TT_Q38_OP_QSA_TEST) {
        if (g_cfg.worker_idx == 0u) {
            mcast_all_workers(TT_Q38_L1_X_ACT_ADDR, 160u * eb);
        }
        sync_chip();
        const uint32_t qpos = cmd.test_pos_override ? cmd.test_pos_override : cmd.pos;
        const uint32_t sel = run_qsa_test(layer_desc(cmd.layer_start), global_desc(), qpos, rows, use_bfp4_kv);
        if (g_cfg.worker_idx == 0u) {
            st.qsa_selected_blocks = sel;
        }
    } else if (cmd.op == TT_Q38_OP_MOE_TEST) {
        if (g_cfg.worker_idx == 0u) {
            mcast_all_workers(TT_Q38_L1_X_ACT_ADDR, 160u * eb);
        }
        sync_chip();
        uint32_t top_e[TT_Q38_TOP_K] = {};
        run_moe_core(layer_desc(cmd.layer_start), rows, top_e, nullptr);
        if (g_cfg.worker_idx == 0u) {
            for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                st.moe_top_experts[k] = top_e[k];
            }
        }
    } else if (cmd.op == TT_Q38_OP_PLE_TEST) {
        if (g_cfg.worker_idx == 0u) {
            mcast_all_workers(TT_Q38_L1_H_RES_ADDR, 160u * eb);
        }
        sync_chip();
        run_ple_step(ple_desc(), cmd.pos, rows);
        sync_h_res_all(rows);
    } else if (cmd.op == TT_Q38_OP_HEAD_TEST) {
        if (g_cfg.worker_idx == 0u) {
            mcast_all_workers(TT_Q38_L1_H_RES_ADDR, 160u * eb);
        }
        sync_chip();
        run_lm_head(global_desc(), global_desc().term_gr, rows, dump_logits, st);
    } else if (cmd.op == TT_Q38_OP_MTP_TEST) {
        if (g_cfg.worker_idx == 0u) {
            mcast_all_workers(TT_Q38_L1_H_RES_ADDR, 160u * eb);
            mcast_all_workers(TT_Q38_L1_X_ACT_ADDR, 160u * eb);
        }
        sync_chip();
        run_mtp_input_fusion(global_desc(), rows);
        const Qwen38LayerDesc &ld = layer_desc(48u);
        const uint32_t sel = run_qsa_layer(ld, global_desc(), cmd.pos, rows, use_bfp4_kv);
        uint32_t top_e[TT_Q38_TOP_K] = {};
        run_moe_layer(ld, rows, top_e);
        if (cmd.flags & TT_Q38_FLAG_COMPUTE_HEAD) {
            run_lm_head(global_desc(), global_desc().mtp_term_gr, rows, dump_logits, st);
        } else if (g_h_res_f32_valid && g_cfg.worker_idx == 0u) {
            const auto *hf = (const float *)(TT_Q38_L1_H_RES_ADDR + 0x2000u);
            auto *hb = (uint16_t *)TT_Q38_L1_H_RES_ADDR;
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                hb[i] = q38_f32_to_bf16(hf[i]);
            }
        }
        if (g_cfg.worker_idx == 0u) {
            st.qsa_selected_blocks = sel;
            for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                st.moe_top_experts[k] = top_e[k];
            }
        }
    } else if (cmd.op == TT_Q38_OP_FORWARD_FULL) {
        const Qwen38GlobalDesc &gd = global_desc();
        if (cmd.flags & TT_Q38_FLAG_HOST_EMBED) {
            if (g_cfg.worker_idx == 0u) {
                mcast_all_workers(TT_Q38_L1_H_RES_ADDR, 160u * eb);
            }
            sync_chip();
        } else if (gd.embed_dram_addr != 0u) {
            load_embed_to_tiled(gd, cmd.token_ids, rows, TT_Q38_L1_H_RES_ADDR);
        }

        const Qwen38PleDesc &ple = ple_desc();
        for (uint32_t l = cmd.layer_start; l < cmd.layer_end; ++l) {
            if (l == TT_Q38_PLE_LAYER && ple.enabled && (cmd.flags & TT_Q38_FLAG_RUN_PLE)) {
                const uint32_t tp = wall_clock();
                if (g_h_res_f32_valid) {
                    if (g_cfg.worker_idx == 0u) {
                        const auto *hf = (const float *)(TT_Q38_L1_H_RES_ADDR + 0x2000u);
                        auto *hb = (uint16_t *)TT_Q38_L1_H_RES_ADDR;
                        for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                            hb[i] = q38_f32_to_bf16(hf[i]);
                        }
                    }
                    sync_chip_release_mcast(TT_Q38_L1_H_RES_ADDR, TT_Q38_DIM * 2u);
                    run_ple_step(ple, cmd.pos, rows);
                    sync_h_res_all(rows);
                    g_h_res_f32_valid = false;
                } else {
                    sync_h_res_all(rows);
                    run_ple_step(ple, cmd.pos, rows);
                    sync_h_res_all(rows);
                }
                if (g_cfg.worker_idx == 0u) {
                    st.stage_cycles[4] += wall_clock() - tp;
                }
            }
            const Qwen38LayerDesc &ld = layer_desc(l);
            const uint32_t ta = wall_clock();
            if (ld.is_qsa) {
                const uint32_t sel = run_qsa_layer(ld, gd, cmd.pos, rows, use_bfp4_kv);
                if (g_cfg.worker_idx == 0u) {
                    st.stage_cycles[2] += wall_clock() - ta;
                    st.qsa_selected_blocks = sel;
                }
            } else {
                run_gdn_layer(ld, rows);
                if (g_cfg.worker_idx == 0u) {
                    st.stage_cycles[1] += wall_clock() - ta;
                }
            }
            const uint32_t tm = wall_clock();
            uint32_t top_e[TT_Q38_TOP_K] = {};
            run_moe_layer(ld, rows, top_e);
            if ((cmd.flags & TT_Q38_FLAG_TRACE_RMS) && l < 16u) {
                // Sub-stage cycles exported at end of forward below (avoid sync_h_res_all distortion!).
            }
            if (g_cfg.worker_idx == 0u) {
                st.stage_cycles[3] += wall_clock() - tm;
                for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                    st.moe_top_experts[k] = top_e[k];
                }
            }
        }
        if (cmd.flags & TT_Q38_FLAG_COMPUTE_HEAD) {
            const uint32_t th = wall_clock();
            run_lm_head(gd, gd.term_gr, rows, dump_logits, st);
            if (g_cfg.worker_idx == 0u) {
                st.stage_cycles[6] += wall_clock() - th;
            }
        }
        if ((cmd.flags & TT_Q38_FLAG_SAVE_CKPT) || !(cmd.flags & TT_Q38_FLAG_COMPUTE_HEAD)) {
            if (g_h_res_f32_valid) {
                if (g_cfg.worker_idx == 0u) {
                    const auto *hf = (const float *)(TT_Q38_L1_H_RES_ADDR + 0x2000u);
                    auto *hb = (uint16_t *)TT_Q38_L1_H_RES_ADDR;
                    for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                        hb[i] = q38_f32_to_bf16(hf[i]);
                    }
                }
                sync_chip_release_mcast(TT_Q38_L1_H_RES_ADDR, TT_Q38_DIM * 2u);
            } else if (rows == 1u && cmd.layer_end > cmd.layer_start) {
                sync_h_res_all(1u);
            }
        }
        if (g_cfg.worker_idx == 0u && (cmd.flags & TT_Q38_FLAG_TRACE_RMS)) {
            for (uint32_t i = 0u; i < 16u; ++i) {
                st.trace_rms[i] = float(g_sub_cyc[i]) * (1.0f / 1350000.0f);
            }
        }
    } else if (cmd.op == TT_Q38_OP_MTP_DRAFT) {
        run_mtp_draft_k(global_desc(), layer_desc(48u), rows, cmd.pos, cmd.token_ids[0], cmd.layer_start, cmd.layer_end,
                        use_bfp4_kv, st);
    } else if (cmd.op == TT_Q38_OP_ROLLBACK_CKPT) {
        run_rollback_ckpt((const Qwen38LayerDesc *)TT_Q38_L1_LAYERS_ADDR, ple_desc(), cmd.layer_start, cmd.layer_end,
                          cmd.test_cols);
    } else if (cmd.op == TT_Q38_OP_MTP_PREFILL) {
        run_mtp_prefill(global_desc(), layer_desc(48u), rows, cmd.pos, cmd.token_ids, cmd.layer_start, cmd.layer_end,
                        use_bfp4_kv);
    } else if (cmd.op == TT_Q38_OP_WRAP_TEST) {
        // Race-free live wraparound test across 2^31 (0x7FFFFFFC -> 0x80000004) and 2^32 (0xFFFFFFFC -> 0x00000004).
        const uint32_t seed = cmd.pos;
        const uint32_t iters = cmd.rows ? cmd.rows : 8u;
        sync_chip();
        if (g_cfg.worker_idx == 0u) {
            PHYS_WR32(TT_Q38_L1_BARRIER_ADDR, seed * (g_cfg.num_workers - 1u));
            FENCE();
        }
        sync_chip_release_mcast(TT_Q38_L1_PHASE_ADDR, 0u);
        PHYS_WR32(TT_Q38_L1_PHASE_ADDR, seed);
        FENCE();
        g_phase = seed;
        g_bar_cnt = seed;
        for (uint32_t it = 0u; it < iters; ++it) {
            if (g_cfg.worker_idx == 0u) {
                PHYS_WR32(TT_Q38_L1_AG_BUF_ADDR + g_cfg.chip_idx * 5120u, seed + it + g_cfg.chip_idx * 100u);
                ring_all_gather(5120u);
            }
            sync_chip_mcast(TT_Q38_L1_AG_BUF_ADDR, 256u);
            sync_chip_release_mcast(TT_Q38_L1_AG_BUF_ADDR, 64u);
        }
        if (g_cfg.worker_idx == 0u) {
            st.top1_tok[0] = int32_t(g_phase);
            uint32_t sum = 0u;
            for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
                sum += PHYS_RD32(TT_Q38_L1_AG_BUF_ADDR + c * 5120u);
            }
            st.top1_tok[1] = int32_t(sum);
        }
    }

    if (g_cfg.worker_idx == 0u) {
        st.total_cycles = wall_clock() - t0;
    }
}

} // namespace q38fw

extern "C" void brisc_main() {
    using namespace q38fw;

    // 1. Copy boot-time config from L1_CONFIG_ADDR (aliases REDUCE_ADDR) into BSS before clearing sync slots.
    const auto *cfg_src = (const volatile uint32_t *)TT_Q38_L1_CONFIG_ADDR;
    auto *cfg_dst = (uint32_t *)&g_cfg;
    for (uint32_t i = 0u; i < sizeof(Qwen38Config) / 4u; ++i) {
        cfg_dst[i] = cfg_src[i];
    }
    g_phase = 0u;
    g_bar_cnt = 0u;
    g_eth_seq = 0u;
    g_last_eth_bytes = 0u;
    g_cast_reserve = g_cfg.cast_reserve;

    hw_init();
    brisc_noc_init();

    // Host zeroes BARRIER_ADDR, PHASE_ADDR, ETH_DONE_ADDR, CMD_ADDR, STATUS_ADDR before releasing BRISC.
    sync_chip();
    load_descriptors_from_dram();

    volatile Qwen38Cmd &cmd_l1 = *(volatile Qwen38Cmd *)TT_Q38_L1_CMD_ADDR;
    volatile Qwen38Status &st_l1 = *(volatile Qwen38Status *)TT_Q38_L1_STATUS_ADDR;
    if (g_cfg.worker_idx == 0u) {
        FENCE();
        st_l1.done_seq = 0xB0070001u;
        FENCE();
    }
    uint32_t seen_seq = 0u;

    for (;;) {
        if (g_cfg.worker_idx == 0u) {
            for (;;) {
                FENCE();
                const uint32_t seq = cmd_l1.seq;
                if (seq != seen_seq) {
                    break;
                }
            }
            mcast_all_workers(TT_Q38_L1_CMD_ADDR, sizeof(Qwen38Cmd));
        }
        sync_chip();

        Qwen38Cmd cmd{};
        const auto *cs = (const volatile uint32_t *)TT_Q38_L1_CMD_ADDR;
        auto *cd = (uint32_t *)&cmd;
        for (uint32_t i = 0u; i < sizeof(Qwen38Cmd) / 4u; ++i) {
            cd[i] = cs[i];
        }
        seen_seq = cmd.seq;

        if (cmd.op == TT_Q38_OP_STOP) {
            if (g_cfg.worker_idx == 0u) {
                FENCE();
                st_l1.done_seq = TT_Q38_OP_STOP;
                FENCE();
            }
            for (;;) {
            }
        }

        dispatch_cmd(cmd, st_l1);
        sync_chip();
        if (g_cfg.worker_idx == 0u) {
            FENCE();
            st_l1.done_seq = seen_seq;
            FENCE();
        }
    }
}
