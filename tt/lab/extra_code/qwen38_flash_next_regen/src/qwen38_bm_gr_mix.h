// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Multi-row GR fused up_proj + 4-stream SFPU mix, H_res initializer, and direct-from-Leads K-part pull.
#pragma once

#include "qwen38_bm_gr_sfpu.h"

namespace q38bm {

[[gnu::noinline]] static void gr_up_proj_mix_group(uint32_t stage_up, uint32_t ctrl_g_l1, uint32_t norm4_l1,
                                                   uint32_t out_bf16, uint32_t ar, bool row1) {
    mvmul_setup(TT_Q38_WFMT_BFP8, 20u, ctrl_g_l1, false, row1);
    TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);
    set_cfg_pipelined(65u, (20u << 16) | 16u);
    for (uint32_t st_i = 0u; st_i < 4u; ++st_i) {
        if (st_i > 0u) {
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
        }
        set_base_pipelined(L1Base::Unpack0, stage_up + st_i * 5440u);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
        const uint32_t d0 = st_i * 16u, d8 = d0 + 8u;
        const uint32_t bcast = row1 ? 1u : 0u;
        for (uint32_t g = 0u; g < 5u; ++g) {
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            tensix_instruction(TT_OP_MVMUL(0u, bcast, 2u, d0));
            tensix_instruction(TT_OP_MVMUL(0u, bcast, 2u, d8));
            tensix_instruction(TT_OP_MVMUL(0u, bcast, 2u, d0));
            if (g_bm_hifi2) {
                tensix_instruction(TT_OP_MVMUL(0u, bcast, 4u, d8));
                tensix_instruction(TT_OP_MVMUL(0u, bcast, 2u, d0));
                tensix_instruction(TT_OP_MVMUL(0u, bcast, 2u, d8));
                tensix_instruction(TT_OP_MVMUL(0u, bcast, 2u, d0));
            }
            tensix_instruction(TT_OP_MVMUL(3u, bcast, 7u, d8));
        }
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    for (uint32_t st_i = 0u; st_i < 4u; ++st_i) {
        const uint32_t d0 = st_i * 16u, d8 = d0 + 8u;
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d0));
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d0 + 2u));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, d8));
        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, d8 + 2u));
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d0));
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, d0 + 2u));
        if (!row1 && ar > 4u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d0 + 4u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d0 + 6u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, d8 + 4u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, d8 + 6u));
            TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d0 + 4u));
            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, d0 + 6u));
        }
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU | WAIT_SFPU);
    invalidate_mvmul_cfg();
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (bf16 << 25) | (1u << 29));
    cfg(70u, 0x00000551u);
    cfg(12u, 32u << 16);
    if (row1) {
        sfpu_unpack_bf16_to_dst(norm4_l1, 64u, 64u);
        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 0u + eo));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 16u + eo));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 32u + eo));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 48u + eo));
            TTI_SFPTRANSP(0u, 0u, 0u, 0u);
            sfpu_sigmoid_lreg0();
            TTI_SFPMULI(0x3E80u, 0u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + eo));
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            TTI_SFPTRANSP(0u, 0u, 0u, 0u);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
            TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, eo));
        }
        set_base_cfg(L1Base::Pack, out_bf16);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
        TTI_SETADC(4u, 0u, 1u, 0u);
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
        wait_tensix(WAIT_PACK);
    } else {
        sfpu_unpack_bf16_to_dst(norm4_l1, 512u, 64u);
        const uint32_t nhb = (ar > 4u) ? 2u : 1u;
        for (uint32_t hb = 0u; hb < nhb; ++hb) {
            const uint32_t roff = hb * 4u;
            for (uint32_t st_i = 0u; st_i < 4u; ++st_i) {
                for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, st_i * 16u + roff + eo));
                    sfpu_sigmoid_lreg0();
                    TTI_SFPMULI(0x3E80u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + st_i * 8u + roff + eo));
                    TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                    if (st_i > 0u) {
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, roff + eo));
                        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                    }
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, roff + eo));
                }
            }
        }
        if (ar <= 4u) {
            TTI_SFPLOADI(0u, 0u, 0u);
            TTI_SFPSTORE(0u, 3u, 0u, 4u);
            TTI_SFPSTORE(0u, 3u, 0u, 6u);
        }
        sfpu_pack_blocks(0u, 2u, out_bf16);
        if (ar < 8u) {
            auto *op = (uint32_t *)out_bf16;
            for (uint32_t r = ar; r < 8u; ++r) {
                for (uint32_t w = 0u; w < 8u; ++w) {
                    op[r * 8u + w] = 0u;
                }
            }
        }
    }
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE_L1();
}

// 64-core resident H_res mapping on 480c silicon (8 Leads + 56 Helpers 56..111 -> 10 strips = 160 dims/core!):
//   q == 0 -> Lead s       (0..3)          |  q == 8 -> Lead s+4     (4..7)
//   q in 1..7  -> Helper 56+(q-1)*4+s      |  q in 9..15 -> Helper 84+(q-9)*4+s
// Helper L1 layout (100% disjoint from QSA merge 0..47, GDN 2-strip 0..47, down_proj 0..29, & all SCRATCH!):
//   B==1 (g_gr32_use_low=true,  ng=1): H_res 0x124800 (5 KB), norm 0x125C00 (2.5 KB), nw 0x126600, tmp 0x126800,
//                                      bak 0x127200 (< 0x12A000 GDN_STATE!)
//   B>1  (g_gr32_use_low=false, ng<=4): H_res 0x130000 (20 KB), norm 0x135000 (10 KB), nw 0x137800, tmp 0x137C00,
//                                      bak 0x138600 (<< 0x14D000 GDN_CONV_B8!)
inline bool g_gr32_use_low = false;

static inline bool gr32_enabled() {
    return g_cfg.num_leads >= 8u && g_cfg.num_helpers >= 112u;
}
static inline bool gr32_is_owner() {
    return gr32_enabled() && (g_cfg.is_lead || g_cfg.helper_idx >= 56u);
}
static inline void gr32_my_sq(uint32_t &s, uint32_t &q) {
    if (g_cfg.is_lead) {
        s = g_cfg.core_idx & 3u;
        q = (g_cfg.core_idx >> 2) * 8u;
    } else {
        const uint32_t idx = g_cfg.helper_idx - 56u;
        s = idx & 3u;
        const uint32_t b = idx >> 2;
        q = (b < 7u) ? (b + 1u) : (b + 2u);
    }
}
static inline uint32_t gr32_owner_id(uint32_t s, uint32_t q) {
    return q * 4u + s; // 0..63 (Root is id 0 = Lead 0!)
}
static inline uint32_t gr32_owner_coord(uint32_t s, uint32_t q) {
    if (q == 0u)
        return g_cfg.lead_coords[s];
    if (q == 8u)
        return g_cfg.lead_coords[4u + s];
    const uint32_t b = (q < 8u) ? (q - 1u) : (q - 2u);
    return g_cfg.helper_coords[56u + b * 4u + s];
}
static inline uint32_t gr32_hres_addr(uint32_t q) {
    if (q == 0u || q == 8u)
        return TT_BM_L1_LEAD_HRES_ADDR;
    return g_gr32_use_low ? 0x124800u : 0x130000u;
}
static inline uint32_t gr32_norm_addr(uint32_t q) {
    if (q == 0u || q == 8u)
        return TT_BM_L1_LEAD_NORM_ADDR;
    return g_gr32_use_low ? 0x125C00u : 0x135000u;
}
static inline uint32_t gr32_nw_addr(uint32_t q) {
    if (q == 0u || q == 8u)
        return TT_BM_L1_LEAD_GR_TMP_ADDR + 0x0900u;
    return g_gr32_use_low ? 0x126600u : 0x137800u;
}
static inline uint32_t gr32_tmp_addr(uint32_t q) {
    if (q == 0u || q == 8u)
        return TT_BM_L1_LEAD_GR_TMP_ADDR;
    return g_gr32_use_low ? 0x126800u : 0x137C00u;
}
static inline uint32_t gr32_bak_addr(uint32_t q) {
    if (q == 0u || q == 8u)
        return TT_BM_L1_LEAD_NORM_ADDR + 0x0A000u;
    return g_gr32_use_low ? 0x127200u : 0x138600u; // 5 KB on Helpers (8 rows x 10 strips x 64 B!)
}

[[gnu::noinline, gnu::optimize("Os")]] static void gr_init_hres_from_xact(uint32_t rows,
                                                                          uint32_t ttsim_hres_dram = 0u) {
    const bool row1 = (rows == 1u);
    const uint32_t ng = row1 ? 1u : ((rows + 7u) >> 3);
    if (gr32_enabled()) {
        if (!gr32_is_owner())
            return;
        uint32_t s = 0u, q = 0u;
        gr32_my_sq(s, q);
        const uint32_t h_base = gr32_hres_addr(q);
        if (row1) {
            const auto *src = (const uint16_t *)(TT_BM_L1_X_ACT_ADDR + q * 320u);
            auto *dst = (uint32_t *)h_base;
            for (uint32_t i = 0u; i < 160u; ++i)
                dst[i] = uint32_t(src[i]) << 16;
        } else {
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
                const auto *src = (const uint16_t *)(TT_BM_L1_X_ACT_ADDR + g * TT_BM_X_GROUP_STRIDE + q * 2560u);
                auto *dst = (uint32_t *)(h_base + g * 5120u);
                for (uint32_t st = 0u; st < 10u; ++st) {
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            const uint32_t idx = (st * 8u + r) * 16u + l;
                            dst[idx] = (r < ar) ? (uint32_t(src[idx]) << 16) : 0u;
                        }
                    }
                }
            }
        }
        return;
    }
    if (!g_cfg.is_lead || g_cfg.core_idx != 0u) {
        return;
    }
    if (row1) {
        const auto *src = (const uint16_t *)TT_BM_L1_X_ACT_ADDR;
        for (uint32_t s = 0u; s < 4u; ++s) {
            auto *dst = (float *)(TT_BM_L1_LEAD_HRES_ADDR + s * 10240u);
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                dst[i] = q38_bf16_to_f32(src[i]);
            }
        }
    } else {
        for (uint32_t g = 0u; g < ng; ++g) {
            const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
            const auto *src = (const uint16_t *)(TT_BM_L1_X_ACT_ADDR + g * TT_BM_X_GROUP_STRIDE);
            for (uint32_t half = 0u; half < 2u; ++half) {
                auto *dst = (float *)TT_BM_L1_LEAD_HRES_ADDR;
                for (uint32_t st = 0u; st < 80u; ++st) {
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            const uint32_t si = ((half * 80u + st) * 8u + r) * 16u + l;
                            dst[(st * 8u + r) * 16u + l] = (r < ar) ? q38_bf16_to_f32(src[si]) : 0.0f;
                        }
                    }
                }
                FENCE_L1();
                for (uint32_t s = 0u; s < 4u; ++s) {
                    noc_write_sync(g_cfg.dram_coord[s], ttsim_hres_dram + (g * 2u + half) * 40960u,
                                   TT_BM_L1_LEAD_HRES_ADDR, 40960u);
                }
            }
        }
    }
}

static inline void gr_prefetch_down(const BmGrDesc &gr) {
    if (g_cfg.is_lead) {
        return;
    }
    const uint32_t h = g_cfg.helper_idx;
    if (gr32_enabled() && h >= 56u) {
        uint32_t s = 0u, q = 0u;
        gr32_my_sq(s, q);
        noc_read_async(g_cfg.dram_coord[s], gr.hc_norm_addr + q * 320u, gr32_nw_addr(q), 320u, 11u);
        return;
    }
    const uint32_t total_s = gr.down_strips;
    const uint32_t first_s = (total_s * g_cfg.chip_idx) / g_cfg.num_chips;
    const uint32_t end_s = (total_s * (g_cfg.chip_idx + 1u)) / g_cfg.num_chips;
    const uint32_t total_parts = (end_s - first_s) * 5u;
    if (h < total_parts) {
        constexpr uint32_t kPartBytes = 2048u * 17u;
        noc_read_async(g_cfg.dram_coord[h & 7u], gr.down_dram_addr + (h >> 3) * kPartBytes, TT_BM_L1_W_STAGE_ADDR,
                       kPartBytes, 0u);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void
gr_pull_kpart_ttsim(uint32_t gs0, uint32_t g, uint32_t dst_l1, bool row1, uint32_t ttsim_norm_dram, uint32_t rd_id) {
    uint32_t done = 0u;
    while (done < 128u) {
        const uint32_t gs = gs0 + done;
        const uint32_t s = gs / 160u;
        const uint32_t rem = gs - s * 160u;
        const uint32_t half = rem / 80u;
        const uint32_t lst = rem - half * 80u;
        const uint32_t cnt = (80u - lst < 128u - done) ? (80u - lst) : (128u - done);
        if (row1) {
            noc_read_async(g_cfg.root_noc0, TT_BM_L1_LEAD_NORM_ADDR + (s * 2u + half) * 2560u + lst * 32u,
                           dst_l1 + done * 32u, cnt * 32u, rd_id);
        } else {
            noc_read_async(g_cfg.dram_coord[s], ttsim_norm_dram + (g * 2u + half) * 20480u + lst * 256u,
                           dst_l1 + done * 256u, cnt * 256u, rd_id);
        }
        done += cnt;
    }
}

static inline void gr_pull_kpart_group(uint32_t part, uint32_t g, uint32_t dst_l1, bool row1,
                                       uint32_t ttsim_norm_dram, uint32_t rd_id = ID_SYNC,
                                       uint32_t rd_noc = NOC0_BASE) {
    const uint32_t st_b = row1 ? 32u : 256u;
    const uint32_t gs0 = part * 128u;
    if (__builtin_expect(!gr32_enabled(), 0)) {
        return gr_pull_kpart_ttsim(gs0, g, dst_l1, row1, ttsim_norm_dram, rd_id);
    }
    uint32_t done = 0u;
    const uint32_t sl_g_stride = row1 ? 320u : 2560u; // 10 strips per slice!
    // Dual-NoC split (<=7 reads on rd_noc + <=7 reads on alt_noc) + incremental (s,q,lst) -> ZERO DIVU & ZERO mid-loop
    // wait!
    const uint32_t alt_noc = (g_cfg.is_silicon && rd_noc == NOC0_BASE) ? NOC1_BASE : NOC0_BASE;
    uint32_t s = gs0 / 160u;
    const uint32_t rem0 = gs0 - s * 160u;
    uint32_t q = rem0 / 10u;
    uint32_t lst = rem0 - q * 10u;
    uint32_t seg = 0u;
    while (done < 128u) {
        const uint32_t cnt = (10u - lst < 128u - done) ? (10u - lst) : (128u - done);
        const uint32_t noc = (g_cfg.is_silicon && (seg & 1u)) ? alt_noc : rd_noc;
        noc_read_1_on(noc, gr32_owner_coord(s, q), gr32_norm_addr(q) + g * sl_g_stride + lst * st_b,
                      dst_l1 + done * st_b, cnt * st_b, rd_id);
        if (!g_cfg.is_silicon && ((seg & 7u) == 7u)) {
            noc_wait_id(rd_noc, rd_id);
        }
        ++seg;
        done += cnt;
        lst += cnt;
        if (lst == 10u) {
            lst = 0u;
            if (++q == 16u) {
                q = 0u;
                ++s;
            }
        }
    }
}

} // namespace q38bm
