// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// LM Head (on-the-fly top-1/top-32 + 4-chip ERISC1 AG) and MTP input fusion for `brisc_qwen38.cpp`.
#pragma once

#include "qwen38_brisc_gr_ple.h"

namespace q38fw {

struct WorkerTop {
    float top1_val[TT_Q38_MAX_ROWS];   // 32 B
    int32_t top1_tok[TT_Q38_MAX_ROWS]; // 32 B
    float top32_val[32];               // 128 B
    int32_t top32_tok[32];             // 128 B
};
static_assert(sizeof(WorkerTop) == 320u);
static_assert(120u * 384u <= 0x18000u); // fits in 96 KB SCRATCH_Y_AUX

static inline bool top_better(float va, int32_t ta, float vb, int32_t tb) {
    return (va > vb) || (va == vb && ta < tb);
}

static inline void top32_insert(float vals[32], int32_t toks[32], float v, int32_t t) {
    // Keep vals[0..31] sorted descending (worst at index 31).
    if (!top_better(v, t, vals[31], toks[31])) {
        return;
    }
    uint32_t pos = 31u;
    while (pos > 0u && top_better(v, t, vals[pos - 1u], toks[pos - 1u])) {
        vals[pos] = vals[pos - 1u];
        toks[pos] = toks[pos - 1u];
        --pos;
    }
    vals[pos] = v;
    toks[pos] = t;
}

static inline void run_lm_head_core(const Qwen38GlobalDesc &gd, uint32_t rows, bool dump_logits,
                                    volatile Qwen38Status &st) {
    const Qwen38MatDesc &mat = gd.lm_head;
    uint32_t s0 = 0u;
    uint32_t s1 = 0u;
    q38_strip_range(mat.total_strips, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
    const uint32_t count = s1 - s0;
    const uint32_t vocab_base = g_cfg.chip_idx * mat.total_strips * 16u;

    WorkerTop wt{};
    for (uint32_t r = 0u; r < TT_Q38_MAX_ROWS; ++r) {
        wt.top1_val[r] = -1e30f;
        wt.top1_tok[r] = 0;
    }
    for (uint32_t i = 0u; i < 32u; ++i) {
        wt.top32_val[i] = -1e30f;
        wt.top32_tok[i] = 0x7FFFFFFF;
    }

    if (count > 0u) {
        const bool row1 = (rows == 1u);
        const uint32_t k_tiles = mat.cols / 16u;
        const uint32_t dnoc = noc_base(g_cfg.dram_noc);
        const uint32_t dram_base = mat.dram_addr + g_cfg.dram_sub * mat.max_strips_per_w * mat.strip_bytes;
        const bool hifi2 = (mat.wfmt == TT_Q38_WFMT_BF16) || (mat.wfmt == TT_Q38_WFMT_BFP8 && !g_bfp8_lofi);
        mvmul_setup(mat.wfmt, k_tiles, TT_Q38_L1_X_ACT_ADDR, true, row1);

        for (uint32_t i = 0u; i < 2u && i < count; ++i) {
            const uint32_t slot = i & 1u;
            noc_read_chunked_async(dnoc, g_cfg.dram_coord, dram_base + i * mat.strip_bytes,
                                   TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE, mat.strip_bytes, slot, 0u);
        }
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t slot = i & 1u;
            noc_wait_id(dnoc, slot);
            const uint32_t stage = TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE;
            const uint32_t naddr = (i + 2u < count) ? (dram_base + (i + 2u) * mat.strip_bytes) : 0u;
            const uint32_t nbytes = (i + 2u < count) ? mat.strip_bytes : 0u;
            if (row1) {
                if (hifi2) {
                    mvmul_one_strip<true, true>(stage, TT_Q38_SCRATCH_Y_LOCAL, k_tiles, mat.wfmt, dnoc, naddr, nbytes,
                                                slot);
                } else {
                    mvmul_one_strip<false, true>(stage, TT_Q38_SCRATCH_Y_LOCAL, k_tiles, mat.wfmt, dnoc, naddr, nbytes,
                                                 slot);
                }
            } else {
                if (hifi2) {
                    mvmul_one_strip<true, false>(stage, TT_Q38_SCRATCH_Y_LOCAL, k_tiles, mat.wfmt, dnoc, naddr, nbytes,
                                                 slot);
                } else {
                    mvmul_one_strip<false, false>(stage, TT_Q38_SCRATCH_Y_LOCAL, k_tiles, mat.wfmt, dnoc, naddr, nbytes,
                                                  slot);
                }
            }
            const auto *y = (const float *)TT_Q38_SCRATCH_Y_LOCAL;
            const uint32_t tok0 = vocab_base + (s0 + i) * 16u;
            for (uint32_t r = 0u; r < rows; ++r) {
                const float *yr = y + r * 16u;
                for (uint32_t l = 0u; l < 16u; ++l) {
                    const float v = yr[l];
                    const int32_t tok = int32_t(tok0 + l);
                    if (top_better(v, tok, wt.top1_val[r], wt.top1_tok[r])) {
                        wt.top1_val[r] = v;
                        wt.top1_tok[r] = tok;
                    }
                    if (r == 0u) {
                        top32_insert(wt.top32_val, wt.top32_tok, v, tok);
                    }
                }
            }
            if (dump_logits && gd.logits_dram_addr != 0u) {
                const uint32_t l_off = (g_cfg.dram_sub * mat.max_strips_per_w + i) * 64u;
                noc_write_sync(dnoc, g_cfg.dram_coord, gd.logits_dram_addr + l_off, TT_Q38_SCRATCH_Y_LOCAL, 64u);
            }
        }
    }

    auto *my_slot = (WorkerTop *)(TT_Q38_SCRATCH_Y_LOCAL + 0x1000u);
    *my_slot = wt;
    if (g_cfg.worker_idx == 0u) {
        *(WorkerTop *)TT_Q38_SCRATCH_Y_AUX = wt;
    } else {
        noc_write_sync(gather_noc(), g_cfg.coord_noc, TT_Q38_SCRATCH_Y_AUX + g_cfg.worker_idx * 384u,
                       TT_Q38_SCRATCH_Y_LOCAL + 0x1000u, sizeof(WorkerTop));
    }
    sync_chip();

    if (g_cfg.worker_idx == 0u) {
        WorkerTop chip_top = *(const WorkerTop *)TT_Q38_SCRATCH_Y_AUX;
        for (uint32_t w = 1u; w < g_cfg.num_workers; ++w) {
            const auto &src = *(const WorkerTop *)(TT_Q38_SCRATCH_Y_AUX + w * 384u);
            for (uint32_t r = 0u; r < rows; ++r) {
                if (top_better(src.top1_val[r], src.top1_tok[r], chip_top.top1_val[r], chip_top.top1_tok[r])) {
                    chip_top.top1_val[r] = src.top1_val[r];
                    chip_top.top1_tok[r] = src.top1_tok[r];
                }
            }
            for (uint32_t i = 0u; i < 32u; ++i) {
                top32_insert(chip_top.top32_val, chip_top.top32_tok, src.top32_val[i], src.top32_tok[i]);
            }
        }
        auto *my_ag = (WorkerTop *)(TT_Q38_L1_AG_BUF_ADDR + g_cfg.chip_idx * 512u);
        *my_ag = chip_top;
        ring_all_gather(512u);

        WorkerTop glob = *(const WorkerTop *)TT_Q38_L1_AG_BUF_ADDR;
        for (uint32_t c = 1u; c < g_cfg.num_chips; ++c) {
            const auto &src = *(const WorkerTop *)(TT_Q38_L1_AG_BUF_ADDR + c * 512u);
            for (uint32_t r = 0u; r < rows; ++r) {
                if (top_better(src.top1_val[r], src.top1_tok[r], glob.top1_val[r], glob.top1_tok[r])) {
                    glob.top1_val[r] = src.top1_val[r];
                    glob.top1_tok[r] = src.top1_tok[r];
                }
            }
            for (uint32_t i = 0u; i < 32u; ++i) {
                top32_insert(glob.top32_val, glob.top32_tok, src.top32_val[i], src.top32_tok[i]);
            }
        }
        for (uint32_t r = 0u; r < rows; ++r) {
            st.top1_tok[r] = glob.top1_tok[r];
            st.top1_logit[r] = glob.top1_val[r];
        }
        for (uint32_t i = 0u; i < 32u; ++i) {
            st.top32_row0.tokens[i] = glob.top32_tok[i];
            st.top32_row0.logits[i] = glob.top32_val[i];
        }
    }
    sync_chip();
}

[[gnu::noinline]] static void run_lm_head(const Qwen38GlobalDesc &gd, const Qwen38GrDesc &term_gr, uint32_t rows,
                                          bool dump_logits, volatile Qwen38Status &st) {
    float dummy_inj[8] = {};
    run_gr_read(term_gr, rows, dummy_inj);
    run_lm_head_core(gd, rows, dump_logits, st);
}

// MTP input fusion: X_ACT holds token embedding [2560], H_RES holds backbone stream c [2560].
// Output written to H_RES: fc_hidden(global_norm_10240(H_RES)) + fc_embedding(norm_2560(X_ACT)).
static inline void run_mtp_input_fusion(const Qwen38GlobalDesc &gd, uint32_t rows) {
    const uint32_t rp = row_pitch(rows);
    const uint32_t eb = bf16_strip_bytes(rows);
    rms_norm_tiled(TT_Q38_L1_X_ACT_ADDR, gd.mtp_pre_norm_emb, TT_Q38_SCRATCH_KV_BUF, rows, false);
    run_local_mat(gd.mtp_fc_emb, TT_Q38_SCRATCH_KV_BUF, TT_Q38_SCRATCH_Y_LOCAL, false, rows);
    gather_tiled_to_coord(160u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_SCRATCH_Y_AUX, eb);
    if (g_cfg.worker_idx == 0u) {
        mcast_all_workers(TT_Q38_SCRATCH_Y_AUX, 160u * eb);
    }
    sync_chip();

    rms_norm_tiled(TT_Q38_L1_H_RES_ADDR, gd.mtp_pre_norm_hid, TT_Q38_L1_NORM_RES_ADDR, rows, true);
    const uint32_t count = run_local_mat(gd.mtp_fc_hid, TT_Q38_L1_NORM_RES_ADDR, TT_Q38_SCRATCH_Y_LOCAL, false, rows);
    uint32_t s0 = 0u;
    uint32_t s1 = 0u;
    q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
    auto *hp = (uint16_t *)TT_Q38_SCRATCH_Y_LOCAL;
    const auto *ep = (const uint16_t *)TT_Q38_SCRATCH_Y_AUX;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t s = s0 + i;
        for (uint32_t r = 0u; r < rows; ++r) {
            uint16_t *hrow = hp + (i * rp + r) * 16u;
            const uint16_t *erow = ep + (s * rp + r) * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) {
                hrow[l] = q38_f32_to_bf16(q38_bf16_to_f32(hrow[l]) + q38_bf16_to_f32(erow[l]));
            }
        }
    }
    gather_tiled_to_coord(160u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_L1_H_RES_ADDR, eb);
    if (g_cfg.worker_idx == 0u) {
        mcast_all_workers(TT_Q38_L1_H_RES_ADDR, 160u * eb);
    }
    sync_chip();
}

static inline void load_embed_to_tiled(const Qwen38GlobalDesc &gd, const int32_t *token_ids, uint32_t rows,
                                       uint32_t dst_l1) {
    const uint32_t eb = bf16_strip_bytes(rows);
    if (g_cfg.worker_idx == 0u) {
        if (rows == 1u) {
            const uint32_t tok = uint32_t(token_ids[0]);
            const uint32_t ch = tok & 7u;
            const uint32_t off = (tok >> 3) * (TT_Q38_DIM * 2u);
            noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[ch], gd.embed_dram_addr + off, dst_l1, TT_Q38_DIM * 2u);
        } else {
            auto *dst = (uint16_t *)dst_l1;
            for (uint32_t i = 0u; i < 160u * 128u; ++i) {
                dst[i] = 0u;
            }
            for (uint32_t r = 0u; r < rows; ++r) {
                const uint32_t tok = uint32_t(token_ids[r]);
                const uint32_t ch = tok & 7u;
                const uint32_t off = (tok >> 3) * (TT_Q38_DIM * 2u);
                noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[ch], gd.embed_dram_addr + off, TT_Q38_L1_NORM_W_ADDR,
                              TT_Q38_DIM * 2u);
                const auto *emb = (const uint16_t *)TT_Q38_L1_NORM_W_ADDR;
                for (uint32_t s = 0u; s < 160u; ++s) {
                    uint16_t *op = dst + (s * 8u + r) * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        op[l] = emb[s * 16u + l];
                    }
                }
            }
        }
        mcast_all_workers(dst_l1, 160u * eb);
    }
    sync_chip();
}

} // namespace q38fw
