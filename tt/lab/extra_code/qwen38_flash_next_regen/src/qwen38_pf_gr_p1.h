// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Ultra-Fast Zero-Transpose Face-Tiled `H_res` + BFP8 `norm_res` GR Phase 1 (`src/qwen38_pf_gr_p1.h`):
// - Contiguous-`gn` worker partitioning -> each core touches ~1 `lgm`, broadcasting `coeff`/`inv_rms` ONCE per stream!
// - Reads precomputed `coeff = 2*sigmoid(0.25*inj)` from Phase 3 (ZERO `q38_sigmoid` calls in Phase 1!)
// - Caches `H_res` in L1 across Pass 1 -> Pass 2 (ZERO Pass 2 `H_res` DRAM reads!)
// - Packs `norm_res` directly into `4352 B` BFP8 `trisc_mm` blocks (47% less DRAM BW for `down` MM AND Phase 5!)
#pragma once

#include "qwen38_pf_vec.h"

namespace q38pf {

constexpr uint32_t kGrHresBlkBytes = TT_MM_BF16_BLOCK_BYTES; // 8,192 B BF16 face-tiled H_res (2x less DRAM; matches Track 1/2!)
constexpr uint32_t kGrHresRowBytes = TT_Q38_DIM * 4u;        // 10,240 B FP32 (handoff_hres_addr compat)
constexpr uint32_t kGrActInOff = 0x080000u;                  // Repacked 5-N-block [T_loc, 320] SiLU input for `up` MM!
constexpr uint32_t kGrInjOff = 0x100000u;                    // Saved FP32 raw `inj[T_loc][4]` (1024 B/M-blk on ch=lgm&7)
constexpr uint32_t kGrCoeffOff = 0x110000u;                  // Precomputed FP32 `coeff[4][64] = 2*sig(0.25*inj)` (1024 B/M-blk!)
constexpr uint32_t kPfBfp8BlkBytes = 4352u;                  // 256 B exp + 4096 B dat (`trisc_mm` a_bfp8 / o_bfp8 block!)

static inline uint32_t pf_hres_blk_off(uint32_t s, uint32_t lgm, uint32_t gn) {
    return (((lgm >> 3) * 160u) + s * 40u + gn) * kGrHresBlkBytes;
}

// Initialize face-tiled BF16 `H_res[0..3]` directly from prompt embeddings (ZERO FP32 unpack/pack!).
[[maybe_unused, gnu::noinline]] static void pf_gr_init_hres_from_embed(const PfGlobalDesc &gd, const PfScratchDesc &sc,
                                                                       uint32_t seq_len, uint32_t valid_len) {
    const uint32_t nc = g_cfg.num_chips, w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t t_loc = seq_len / nc, sm = t_loc >> 6, t_base = g_cfg.chip_idx * t_loc;
    const uint32_t tok_l1 = TT_PF_L1_ARENA_ADDR;              // up to 16 KB
    const uint32_t bf_rm = TT_PF_L1_ARENA_ADDR + 0x05000u;    // 16 x 5120 B = 80 KB BF16 rows
    const uint32_t bf_tr = TT_PF_L1_ARENA_ADDR + 0x019000u;   // 160 x 512 B = 80 KB transposed BF16

    if (g_cfg.is_root) {
        noc_read_sync(g_cfg.dram_noc0[0], sc.tokens_dram_addr, tok_l1, (seq_len * 4u + 63u) & ~63u);
        mcast_all(tok_l1, tok_l1, (seq_len * 4u + 63u) & ~63u);
    }
    pf_sync_chip();

    const auto *toks = (const uint32_t *)tok_l1;
    const uint32_t n_q16 = sm * 4u;
    for (uint32_t q16 = w; q16 < n_q16; q16 += nw) {
        const uint32_t lgm = q16 >> 2, q = q16 & 3u, r0 = q << 4, tl0 = (lgm << 6) + r0, lch = lgm & 7u;
        uint32_t infl = 0u;
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t tg = t_base + tl0 + r;
            if (tg < valid_len) {
                const uint32_t tid = toks[tg];
                noc_read_async(g_cfg.dram_noc0[tid & 7u], gd.embed_dram_addr + (tid >> 3) * 5120u, bf_rm + r * 5120u,
                               5120u, ID_AUX0, (w + r) & 3u);
                if (++infl == 8u) { noc_wait_id(NOC0_BASE, ID_AUX0); infl = 0u; }
            } else {
                auto *zp = (uint32_t *)(bf_rm + r * 5120u);
                for (uint32_t u = 0u; u < 1280u; ++u) zp[u] = 0u;
            }
        }
        noc_wait_id(NOC0_BASE, ID_AUX0);
        FENCE_L1();
        pf_hw_tr_setup(false);
        for (uint32_t kg = 0u; kg < 20u; ++kg)
            pf_hw_tr_block8(bf_rm + kg * 256u, 5120u, bf_tr + kg * 8u * 512u, 512u, 16u, 8u);
        wait_tensix(WAIT_PACK);
        FENCE();
        uint32_t wr_infl = 0u;
        for (uint32_t gn = 0u; gn < 40u; ++gn) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t base = sc.hres_addr + pf_hres_blk_off(s, lgm, gn);
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[lch], base + fc * 2048u + r0 * 32u,
                                       bf_tr + gn * 2048u + fc * 512u, 512u, ID_OUT_WR, true, (w + fc) & 3u);
                    if (++wr_infl == 8u) { noc_wait_id(NOC1_BASE, ID_OUT_WR); wr_infl = 0u; }
                }
            }
        }
        noc_wait_id(NOC1_BASE, ID_OUT_WR);
    }
    pf_sync_chip();
}

// Issue async `prev_out` DRAM read for `(lgm, gn)` into `buf_l1` on `rd_id` (`ID_AUX0` / `ID_AUX1`).
static inline void pf_gr_issue_prev_out(const PfScratchDesc &sc, uint32_t seq_len, uint32_t lgm, uint32_t gn,
                                        bool prev_is_rs, bool prev_is_moe_640, bool prev_is_bfp8, uint32_t buf_l1,
                                        uint32_t rd_id) {
    const uint32_t nc = g_cfg.num_chips, w = g_cfg.core_idx;
    const uint32_t sm = (seq_len / nc) >> 6, lch = lgm & 7u;
    const uint32_t blk_b = prev_is_bfp8 ? kPfBfp8BlkBytes : TT_MM_BF16_BLOCK_BYTES;
    if (prev_is_rs) {
        const uint32_t ch_slots = (sm + 7u) >> 3, rs_ch_sh = ch_slots * 40u * blk_b;
        const uint32_t off = ((lgm >> 3) * 40u + gn) * blk_b;
        for (uint32_t sc_i = 0u; sc_i < nc; ++sc_i) {
            const uint32_t base =
                (sc_i == g_cfg.chip_idx) ? (sc.rs_src_addr + sc_i * rs_ch_sh) : (sc.rs_dst_addr + sc_i * rs_ch_sh);
            noc_read_chunked(g_cfg.dram_noc0[lch], base + off, buf_l1 + sc_i * blk_b, blk_b, rd_id, (w + sc_i) & 3u);
        }
    } else if (prev_is_moe_640) {
        const uint32_t n_blk64 = 40u / nc, ch_slots = (sm + 7u) >> 3;
        const uint32_t ch_sh_moe = ch_slots * n_blk64 * blk_b;
        const uint32_t sc_i = gn / n_blk64, lgn = gn - sc_i * n_blk64;
        const uint32_t off = sc_i * ch_sh_moe + ((lgm >> 3) * n_blk64 + lgn) * blk_b;
        noc_read_chunked(g_cfg.dram_noc0[lch], sc.rs_dst_addr + off, buf_l1, blk_b, rd_id, w & 3u);
    }
}

// Unpack already-fetched `prev_out` buffer (`buf_l1`) directly into FP32 `Dst[256..511]` (BF16 or BFP8!).
static inline void pf_gr_unpack_prev_out_to_dst(bool prev_is_rs, bool prev_is_moe_640, bool prev_is_bfp8,
                                                uint32_t buf_l1) {
    const uint32_t nc = g_cfg.num_chips;
    if (prev_is_rs) {
        if (prev_is_bfp8) {
            pf_vec_set_unpack_bfp8_16t();
            for (uint32_t fc = 0u; fc < 4u; ++fc) {
                const uint32_t pbase = 256u + fc * 64u;
                pf_vec_unpack_bfp8_face(buf_l1, fc, pbase);
                for (uint32_t sc_i = 1u; sc_i < nc; ++sc_i) {
                    pf_vec_unpack_bfp8_face(buf_l1 + sc_i * kPfBfp8BlkBytes, fc, 0u);
                    for (uint32_t b = 0u; b < 16u; ++b)
                        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                            const uint32_t dr = b * 4u + eo;
                            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, pbase + dr));
                            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, dr));
                            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, pbase + dr));
                        }
                }
            }
        } else {
            for (uint32_t fc = 0u; fc < 4u; ++fc) {
                const uint32_t pbase = 256u + fc * 64u;
                if (fc == 0u) pf_vec_unpack_bf16(buf_l1 + fc * 2048u, 64u, pbase);
                else pf_vec_unpack_bf16_fast(buf_l1 + fc * 2048u, 64u, pbase);
                for (uint32_t sc_i = 1u; sc_i < nc; ++sc_i) {
                    pf_vec_unpack_bf16_fast(buf_l1 + sc_i * 8192u + fc * 2048u, 64u, 0u);
                    for (uint32_t b = 0u; b < 16u; ++b)
                        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                            const uint32_t dr = b * 4u + eo;
                            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, pbase + dr));
                            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, dr));
                            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, pbase + dr));
                        }
                }
            }
        }
    } else if (prev_is_moe_640) {
        if (prev_is_bfp8) {
            pf_vec_set_unpack_bfp8_16t();
            for (uint32_t fc = 0u; fc < 4u; ++fc)
                pf_vec_unpack_bfp8_face(buf_l1, fc, 256u + fc * 64u);
        } else {
            for (uint32_t fc = 0u; fc < 4u; ++fc) {
                if (fc == 0u) pf_vec_unpack_bf16(buf_l1 + fc * 2048u, 64u, 256u + fc * 64u);
                else pf_vec_unpack_bf16_fast(buf_l1 + fc * 2048u, 64u, 256u + fc * 64u);
            }
        }
    }
}

// Convenience wrapper for standalone `pf_gr_write_only_moe`.
static inline void pf_gr_load_prev_out_to_dst(const PfScratchDesc &sc, uint32_t seq_len, uint32_t lgm, uint32_t gn,
                                              bool prev_is_rs, bool prev_is_moe_640, uint32_t po_l1, uint32_t sh_l1,
                                              bool prev_is_bfp8 = false) {
    const uint32_t buf = prev_is_rs ? sh_l1 : po_l1;
    pf_gr_issue_prev_out(sc, seq_len, lgm, gn, prev_is_rs, prev_is_moe_640, prev_is_bfp8, buf, ID_AUX0);
    noc_wait_id(NOC0_BASE, ID_AUX0);
    pf_gr_unpack_prev_out_to_dst(prev_is_rs, prev_is_moe_640, prev_is_bfp8, buf);
}

// Contiguous-`gn` L1-cached GR Phase 1 writing `4352 B` BFP8 `norm_res_addr` directly!
[[gnu::noinline, gnu::optimize("Os")]] static void pf_gr_phase1_write_norm(const PfGrDesc &gr, const PfScratchDesc &sc, uint32_t seq_len,
                                                      uint32_t valid_len, bool has_prev_out, bool prev_is_rs,
                                                      bool prev_is_moe_640, uint32_t prev_coeff_addr,
                                                      bool prev_is_bfp8 = false) {
    const uint32_t nc = g_cfg.num_chips, w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t t_loc = seq_len / nc, sm = t_loc >> 6, t_base = g_cfg.chip_idx * t_loc;
    const uint32_t n_tasks = sm * 40u;
    const uint32_t t_lo = (n_tasks * w) / nw, t_hi = (n_tasks * (w + 1u)) / nw; // Contiguous gn per core!

    const uint32_t hc_l1 = TT_PF_L1_ARENA_ADDR;              // 20 KB
    const uint32_t ss_inbox = TT_PF_L1_ARENA_ADDR + 0x0A4000u;// <= 560 KB above hr_cache (covers 1ch 8-core T=4096!)
    const uint32_t inv_all = TT_PF_L1_ARENA_ADDR + 0x010000u;// 64 KB (fits up to 1ch T=4096: 256 x 256 B!)
    const uint32_t inj_l1 = TT_PF_L1_ARENA_ADDR + 0x020000u; // 1024 B: precomputed coeff[4][64]
    const uint32_t cf_l1 = TT_PF_L1_ARENA_ADDR + 0x021000u;  // 8 KB: 4 x 2048 B BF16 broadcast coeff / inv_rms
    const uint32_t sh_l1 = TT_PF_L1_ARENA_ADDR + 0x025000u;  // 2 x 32 KB double-buffered prev_out / RS shards!
    const uint32_t ss_out = TT_PF_L1_ARENA_ADDR + 0x035000u; // 2 x 4096 B ping-pong ss_out (reused as hc4_l1[2] in P2!)
    const uint32_t nrm_l1 = TT_PF_L1_ARENA_ADDR + 0x037000u; // 2 x 4608 B double-buffered BFP8 norm_res!
    const uint32_t ss_slots = TT_PF_L1_ARENA_ADDR + 0x039400u;// 4 x 256 B batched unicast slots!
    const uint32_t hc4_l1 = ss_out;                          // 2 x 2048 B double-buffered hc4 in Pass 2!
    const uint32_t hr_cache = TT_PF_L1_ARENA_ADDR + 0x03B000u;// <= 12 x 32 KB = 384 KB L1-cached BF16 H_res!

    if (g_cfg.is_root) {
        for (uint32_t s = 0u; s < 4u; ++s)
            noc_read_sync(g_cfg.dram_noc0[s], gr.hc_norm_addr, hc_l1 + s * 5120u, 5120u);
        mcast_all(hc_l1, hc_l1, 4u * 5120u);
    }
    pf_sync_chip();

    // Pass 1: 3-TRISC `TT_MM_TRISC_GR_P1` overlapped with double-buffered `prev_out`, `H_res` DRAM R/W & `ss` unicasts!
    if (t_lo < t_hi) {
        pf_vec_setup(false);
        if (!has_prev_out) pf_vec_set_unpack_bf16_64();
        if (!g_trisc_running) pf_trisc_hw_init_and_start();
        const uint32_t s_i = trisc_issue(0u, TT_MM_TRISC_MOE_INIT, 2u | (63u << 8), 64u);
        trisc_wait(0u, s_i);
    }

    const uint32_t n_own = sm * 4u;
    uint32_t cached_cf_lgm = 0xFFFFFFFFu;
    if (has_prev_out && t_lo < t_hi) {
        const uint32_t lgm0 = t_lo / 40u, gn0 = t_lo - lgm0 * 40u;
        pf_gr_issue_prev_out(sc, seq_len, lgm0, gn0, prev_is_rs, prev_is_moe_640, prev_is_bfp8, sh_l1, ID_AUX0);
    }
    auto finish_stream = [&](uint32_t lgm, uint32_t gn, uint32_t lch, uint32_t hr_t_base, uint32_t s) {
        if (has_prev_out)
            noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[lch], sc.hres_addr + pf_hres_blk_off(s, lgm, gn),
                                 hr_t_base + s * 8192u, 8192u, ID_OUT_WR, (w + s) & 3u);
        const auto *sp = (const uint32_t *)(ss_out + (s & 1u) * 4096u);
        const uint32_t ss_slot = ss_slots + s * 256u;
        auto *cp = (uint32_t *)ss_slot;
        for (uint32_t r = 0u; r < 64u; ++r) cp[r] = sp[r * 16u];
        FENCE_L1();
        const uint32_t oid = lgm * 4u + s, own_w = oid % nw, slot = oid / nw;
        const uint32_t dst_l1 = ss_inbox + (slot * 40u + gn) * 256u;
        if (own_w == w) {
            auto *dp = (uint32_t *)dst_l1;
            for (uint32_t r = 0u; r < 64u; ++r) dp[r] = cp[r];
        } else {
            noc_write_async_on(NOC0_BASE, g_cfg.core_coords[own_w], dst_l1, ss_slot, 256u, ID_UNI, true, 0u);
        }
    };
    for (uint32_t task = t_lo; task < t_hi; ++task) {
        const uint32_t lti = task - t_lo;
        const uint32_t lgm = task / 40u, gn = task - lgm * 40u, lch = lgm & 7u;
        const uint32_t tg0 = t_base + (lgm << 6);
        if (has_prev_out && lti >= 12u) noc_wait_id(NOC1_BASE, ID_OUT_WR);
        const uint32_t hr_t_base = (lti < 12u) ? (hr_cache + lti * 32768u) : (hr_cache + 12u * 32768u);
        noc_read_chunked(g_cfg.dram_noc0[lch], sc.hres_addr + pf_hres_blk_off(0u, lgm, gn), hr_t_base, 8192u, 0u,
                         w & 3u);
        if (has_prev_out) {
            const uint32_t p_sl = lti & 1u, p_id = p_sl ? ID_AUX1 : ID_AUX0;
            if (task + 1u < t_hi) {
                const uint32_t nlgm = (task + 1u) / 40u, ngn = (task + 1u) - nlgm * 40u;
                pf_gr_issue_prev_out(sc, seq_len, nlgm, ngn, prev_is_rs, prev_is_moe_640, prev_is_bfp8,
                                     sh_l1 + (p_sl ^ 1u) * 32768u, p_sl ? ID_AUX0 : ID_AUX1);
            }
            noc_wait_id(NOC0_BASE, p_id);
            if (prev_is_bfp8) pf_vec_set_unpack_bfp8_16t();
            else pf_vec_set_unpack_bf16_64();
            const uint32_t p_nc = prev_is_rs ? nc : 1u, p_bf8 = prev_is_bfp8 ? 1u : 0u;
            const uint32_t p0 = trisc_issue(0u, TT_MM_TRISC_GR_P1, sh_l1 + p_sl * 32768u, p_nc, p_bf8, 0u, 0u);
            const uint32_t p1 = trisc_issue(1u, TT_MM_TRISC_GR_P1, sh_l1 + p_sl * 32768u, p_nc, p_bf8, 0u, 0u);
            const uint32_t p2 = trisc_issue(2u, TT_MM_TRISC_GR_P1, sh_l1 + p_sl * 32768u, p_nc, p_bf8, 0u, 0u);
            if (lgm != cached_cf_lgm) {
                noc_read_sync(g_cfg.dram_noc0[lch], prev_coeff_addr + (lgm >> 3) * 1024u, inj_l1, 1024u);
                const auto *cf_in = (const float *)inj_l1;
                for (uint32_t s = 0u; s < 4u; ++s) {
                    auto *cf = (uint32_t *)(cf_l1 + s * 2048u);
                    for (uint32_t r = 0u; r < 64u; ++r) {
                        const uint16_t bv = q38_f32_to_bf16((tg0 + r < valid_len) ? cf_in[s * 64u + r] : 0.0f);
                        const uint32_t pk = uint32_t(bv) | (uint32_t(bv) << 16);
                        uint32_t *row = cf + r * 8u;
                        for (uint32_t l = 0u; l < 8u; ++l) row[l] = pk;
                    }
                }
                FENCE_L1();
                cached_cf_lgm = lgm;
            }
            trisc_wait(0u, p0);
            trisc_wait(1u, p1);
            trisc_wait(2u, p2);
            if (prev_is_bfp8) pf_vec_set_unpack_bf16_64();
        }
        const uint32_t p1_flags = 1u | (has_prev_out ? 2u : 0u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t hr_l1 = hr_t_base + s * 8192u;
            if (s + 1u < 4u)
                noc_read_chunked(g_cfg.dram_noc0[lch], sc.hres_addr + pf_hres_blk_off(s + 1u, lgm, gn),
                                 hr_t_base + (s + 1u) * 8192u, 8192u, (s + 1u) & 1u, (w + s + 1u) & 3u);
            noc_wait_id(NOC0_BASE, s & 1u);
            const uint32_t cur_ss = ss_out + (s & 1u) * 4096u;
            const uint32_t q0 = trisc_issue(0u, TT_MM_TRISC_GR_P1, hr_l1, cf_l1 + s * 2048u, cur_ss, 0u, p1_flags);
            const uint32_t q1 = trisc_issue(1u, TT_MM_TRISC_GR_P1, hr_l1, cf_l1 + s * 2048u, cur_ss, 0u, p1_flags);
            const uint32_t q2 = trisc_issue(2u, TT_MM_TRISC_GR_P1, hr_l1, cf_l1 + s * 2048u, cur_ss, 0u, p1_flags);
            if (s > 0u) finish_stream(lgm, gn, lch, hr_t_base, s - 1u);
            trisc_wait(0u, q0);
            trisc_wait(1u, q1);
            trisc_wait(2u, q2);
            FENCE();
        }
        finish_stream(lgm, gn, lch, hr_t_base, 3u);
        noc_wait_id(NOC0_BASE, ID_UNI);
    }
    if (has_prev_out) noc_wait_id(NOC1_BASE, ID_OUT_WR);
    pf_sync_chip();

    // Parallel InvRMS reduction across `4 * sm` owners -> Root mcasts `inv_all`!
    for (uint32_t oid = w; oid < n_own; oid += nw) {
        const uint32_t slot = oid / nw;
        auto *out_ir = (float *)(ss_out + 4096u);
        for (uint32_t r = 0u; r < 64u; ++r) out_ir[r] = 0.0f;
        for (uint32_t gn = 0u; gn < 40u; ++gn) {
            const auto *pv = (const float *)(ss_inbox + (slot * 40u + gn) * 256u);
            for (uint32_t r = 0u; r < 64u; ++r) out_ir[r] += pv[r];
        }
        for (uint32_t r = 0u; r < 64u; ++r)
            out_ir[r] = q38_rsqrtf(out_ir[r] * (1.0f / float(TT_Q38_DIM)) + 1e-6f);
        FENCE_L1();
        if (g_cfg.is_root) {
            auto *dp = (uint32_t *)(inv_all + oid * 256u);
            const auto *sp = (const uint32_t *)(ss_out + 4096u);
            for (uint32_t r = 0u; r < 64u; ++r) dp[r] = sp[r];
        } else {
            noc_write_async_on(NOC0_BASE, g_cfg.root_noc0, inv_all + oid * 256u, ss_out + 4096u, 256u, ID_UNI, true, 0u);
            noc_wait_id(NOC0_BASE, ID_UNI);
        }
    }
    pf_sync_chip();
    if (g_cfg.is_root)
        mcast_all(inv_all, inv_all, n_own * 256u);
    pf_sync_chip();

    // Pass 2: 3-TRISC `TT_MM_TRISC_GR_P2` overlapped with double-buffered `hc4_l1` prep + BFP8 `norm_res` DRAM writes!
    auto build_hc4 = [&](uint32_t s, uint32_t gn, uint32_t dst_hc4) {
        const auto *hcb = (const uint16_t *)(hc_l1 + s * 5120u) + gn * 64u;
        auto *hcf = (uint16_t *)dst_hc4;
        for (uint32_t fc = 0u; fc < 4u; ++fc)
            for (uint32_t l = 0u; l < 16u; ++l) {
                const uint16_t wv = q38_f32_to_bf16(1.0f + q38_bf16_to_f32(hcb[fc * 16u + l]));
                hcf[(fc * 4u + 0u) * 16u + l] = wv;
                hcf[(fc * 4u + 1u) * 16u + l] = wv;
                hcf[(fc * 4u + 2u) * 16u + l] = wv;
                hcf[(fc * 4u + 3u) * 16u + l] = wv;
            }
        FENCE_L1();
    };
    if (t_lo < t_hi) {
        pf_vec_set_pack_bfp8_16t();
        pf_vec_set_unpack_bf16_64();
        const uint32_t s_i = trisc_issue(0u, TT_MM_TRISC_MOE_INIT, 2u | (63u << 8), 64u);
        trisc_wait(0u, s_i);
    }
    uint32_t wr_idx = 0u;
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (t_lo < t_hi) {
            const uint32_t lgm0 = t_lo / 40u, gn0 = t_lo - lgm0 * 40u;
            build_hc4(s, gn0, hc4_l1);
        }
        uint32_t cur_ir_lgm = 0xFFFFFFFFu;
        for (uint32_t task = t_lo; task < t_hi; ++task) {
            const uint32_t lti = task - t_lo, hc_sl = lti & 1u;
            const uint32_t lgm = task / 40u, gn = task - lgm * 40u, lch = lgm & 7u;
            const uint32_t gm_160 = (lgm >> 3) * (160u * kPfBfp8BlkBytes);
            const bool cached = (lti < 12u);
            const uint32_t hr_l1 = cached ? (hr_cache + lti * 32768u + s * 8192u) : (hr_cache + 12u * 32768u);
            if (!cached)
                noc_read_chunked(g_cfg.dram_noc0[lch], sc.hres_addr + pf_hres_blk_off(s, lgm, gn), hr_l1, 8192u,
                                 ID_AUX0, (w + s) & 3u);
            uint32_t reload_ir = 0u;
            if (lgm != cur_ir_lgm) {
                const auto *ir = (const float *)(inv_all + (lgm * 4u + s) * 256u);
                auto *irb = (uint32_t *)cf_l1;
                for (uint32_t r = 0u; r < 64u; ++r) {
                    const uint16_t bv = q38_f32_to_bf16(ir[r]);
                    const uint32_t pk = uint32_t(bv) | (uint32_t(bv) << 16);
                    uint32_t *row = irb + r * 8u;
                    for (uint32_t l = 0u; l < 8u; ++l) row[l] = pk;
                }
                FENCE_L1();
                cur_ir_lgm = lgm;
                reload_ir = 1u;
            }
            if (!cached) noc_wait_id(NOC0_BASE, ID_AUX0);
            const uint32_t cur_nrm = nrm_l1 + (wr_idx & 1u) * 4608u;
            if (wr_idx >= 2u)
                noc_wait_id(NOC1_BASE, (wr_idx & 1u) ? ID_OUT_WR : (ID_OUT_WR - 1u));
            const uint32_t cur_hc4 = hc4_l1 + hc_sl * 2048u;
            const uint32_t q0 = trisc_issue(0u, TT_MM_TRISC_GR_P2, hr_l1, cur_hc4, cf_l1, cur_nrm, reload_ir);
            const uint32_t q1 = trisc_issue(1u, TT_MM_TRISC_GR_P2, hr_l1, cur_hc4, cf_l1, cur_nrm, reload_ir);
            const uint32_t q2 = trisc_issue(2u, TT_MM_TRISC_GR_P2, hr_l1, cur_hc4, cf_l1, cur_nrm, reload_ir);
            if (task + 1u < t_hi) {
                const uint32_t nlgm = (task + 1u) / 40u, ngn = (task + 1u) - nlgm * 40u;
                build_hc4(s, ngn, hc4_l1 + (hc_sl ^ 1u) * 2048u);
            }
            trisc_wait(0u, q0);
            trisc_wait(1u, q1);
            trisc_wait(2u, q2);
            FENCE();
            noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[lch],
                               sc.norm_res_addr + gm_160 + (s * 40u + gn) * kPfBfp8BlkBytes, cur_nrm, kPfBfp8BlkBytes,
                               (wr_idx & 1u) ? ID_OUT_WR : (ID_OUT_WR - 1u), true, (w + s) & 3u);
            ++wr_idx;
        }
    }
    noc_wait_id(NOC1_BASE, ID_OUT_WR);
    noc_wait_id(NOC1_BASE, ID_OUT_WR - 1u);
    cfg(68u, 0u);
    pf_sync_chip();
}

} // namespace q38pf
