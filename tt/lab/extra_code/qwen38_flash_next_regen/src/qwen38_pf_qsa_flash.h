// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Ultra-Fast GQA 6:1 Shared B_kv=128 + m_rows=48 (3-Head Stacked!) Flash-Prefill SDPA (`src/qwen38_pf_qsa_flash.h`):
// - Shares EVERY KV DRAM read, BFP8 unpack, hardware transpose, and union mask across all 6 Q-heads (6x less KV work!)
// - Stacks 3 Q-heads (`m_rows = 48` = 2 halves) for 3x fewer FPU `Q@K^T` AND `P@V` calls (`k_tiles = 8` = 128 KV tokens!)
// - Batches `B_kv = 128` (32 KV blocks = 8 KV chunks) -> halves all Tensix `cfg` reloads & `acc` rescales!
// - 100% 32-lane SFPU softmax + `acc = acc * al + dO` + fused `inv_l * sigmoid(gate)` + mirrored dense load balancing!
#pragma once

#include "qwen38_pf_qsa_idx.h"

namespace q38pf {

#if defined(TT_PF_WITH_FLASH_PROBE)
// tt-strata Q-L U2-0 (opt-in probe build, `make.py --env TT_PF_FLASH_PROBE=1`): per core and per QSA layer of a command, the flash
// stage's busy cycles (entry to its final barrier), union KV blocks, KV DMA wait cycles and tiles, at TT_PF_FLASH_PROBE_ADDR (the
// status slot past PfStatus; non-root cores never write it). qwen38-pf-dev reads every core after each chunk (TT_PF_FLASH_PROBE_OUT).
struct PfFlashProbe {
    uint32_t busy, union_blks, kv_wait, tiles;
};
#define TT_PF_FLASH_PROBE_ADDR (TT_PF_L1_STATUS_ADDR + 0x200u)
#define TT_PF_FLASH_PROBE_LAYERS 12u
inline uint32_t g_flash_probe_layer = 0u;
#endif

// 2-half batched 32-lane SFPU + TTI_REPLAY online Flash softmax for ALL 6 Q-heads (`m_rows = 48` per half!):
// Unpacks ALL `n_kc * 48 <= 384` rows into `Dst[0..383]`, shared mask in `Dst[384..511]`, `red`/`mx` in `Dst[384..431]`,
// `sum(P)` in `Dst[432..479]` -> 3x fewer drains, 3x fewer pack-format toggles, 11.5x fewer exp MMIO writes!
[[maybe_unused, gnu::noinline]] static void pf_qsa_sfpu_softmax_6h(uint32_t s_f32, uint32_t p_bf16, uint32_t msk_l1, uint32_t tmp_l1,
                                                     uint32_t n_kc, bool all_unmasked, float m_cur[6][16],
                                                     float l_cur[6][16], float alpha_out[6][16]) {
    const uint32_t mx_l1 = tmp_l1;          // 3072 B: broadcast m_new (48 x 16 F32)
    const uint32_t red_l1 = tmp_l1 + 3072u; // 3072 B: row max / row sum (48 x 16 F32)
    const uint32_t tot_blk = n_kc * 12u;    // <= 96 blocks (384 rows!)
    pf_vec_setup(false);
    pf_sfpu_record_sigmoid_replay(); // slots 0..22 = exp(-|x|) -> L2!
    // Record slots 23..31 (9 insns): 3-head fused `S * 0.0625 + mask` (or `S * 0.0625`)!
    TTI_REPLAY(23u, 9u, 0u, 1u);
    for (uint32_t ql = 0u; ql < 3u; ++ql) {
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ql * 16u));
        if (!all_unmasked) TTI_SFPMAD(0u, 3u, 1u, 0u, 0u);
        else TTI_SFPMUL(0u, 3u, 9u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ql * 16u));
    }
    for (uint32_t hf = 0u; hf < 2u; ++hf) {
        const uint32_t s_hf = s_f32 + hf * 24576u, p_hf = p_bf16 + hf * 12288u;
        // 1. Unpack ALL `tot_blk <= 96` blocks into Dst[0..tot_blk*4-1] + optional mask into Dst[384..384+n_kc*16-1]!
        for (uint32_t b0 = 0u; b0 < tot_blk; b0 += 16u) {
            const uint32_t nb = (tot_blk - b0 < 16u) ? (tot_blk - b0) : 16u;
            pf_vec_unpack_f32(s_hf + b0 * 256u, nb, b0 * 4u);
        }
        if (!all_unmasked) {
            for (uint32_t kc0 = 0u; kc0 < n_kc; kc0 += 4u) {
                const uint32_t cnt = (n_kc - kc0 < 4u) ? (n_kc - kc0) : 4u;
                pf_vec_unpack_f32(msk_l1 + kc0 * 1024u, cnt * 4u, 384u + kc0 * 16u);
            }
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        pf_vec_load_imm(3u, 0.0625f);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t kc = 0u; kc < n_kc; ++kc) {
            const uint32_t m_rel = 384u - kc * 32u; // rwc_d + m_rel == 384 + kc*16 + b*4 + eo!
            for (uint32_t b = 0u; b < 4u; ++b) {
                if (!all_unmasked) tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, m_rel));
                TTI_REPLAY(23u, 9u, 0u, 0u);
                TTI_INCRWC(0u, 2u, 0u, 0u);
                if (!all_unmasked) tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, m_rel));
                TTI_REPLAY(23u, 9u, 0u, 0u);
                TTI_INCRWC(0u, 2u, 0u, 0u);
            }
            TTI_INCRWC(0u, 8u, 0u, 0u);
            TTI_INCRWC(0u, 8u, 0u, 0u);
            TTI_INCRWC(0u, 8u, 0u, 0u);
            TTI_INCRWC(0u, 8u, 0u, 0u); // +16 + 32 = +48 rows to next kc!
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        // 2. Row-wise max across all `n_kc` chunks for all 3 stacked heads -> Dst[384..431] -> 1 single pack!
        for (uint32_t ql = 0u; ql < 3u; ++ql) {
            for (uint32_t b = 0u; b < 4u; ++b) {
                const uint32_t qoff = ql * 16u + b * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, qoff));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, qoff + 2u));
                pf_vec_max_l0_l1();
                for (uint32_t kc = 1u; kc < n_kc; ++kc) {
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, kc * 48u + qoff));
                    pf_vec_max_l0_l1();
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, kc * 48u + qoff + 2u));
                    pf_vec_max_l0_l1();
                }
                pf_vec_hmax8_lreg0();
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 384u + qoff));
            }
        }
        pf_vec_pack(384u, 12u, red_l1);
        wait_tensix(WAIT_PACK);
        FENCE();
        // 3. Update `m_cur` & `alpha` for all 3 heads, broadcast `m_new[48]` -> `mx_l1`!
        const auto *rmx = (const float *)red_l1;
        auto *mxb = (float *)mx_l1;
        for (uint32_t ql = 0u; ql < 3u; ++ql) {
            const uint32_t qh = hf * 3u + ql;
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint32_t ri = ql * 16u + r;
                const float rm = rmx[ri * 16u], mc = m_cur[qh][r], mn = (rm > mc) ? rm : mc;
                alpha_out[qh][r] = (mc > -1e29f && mn > -1e29f) ? q38_expf(mc - mn) : 0.0f;
                m_cur[qh][r] = mn;
                const float mb = (mn > -1e29f) ? mn : 0.0f;
                float *row = mxb + ri * 16u;
                for (uint32_t l = 0u; l < 16u; ++l) row[l] = mb;
            }
        }
        FENCE_L1();
        // 4. TTI_REPLAY 32-lane SFPU `P = exp(S - m_new)` + `sum(P)` in Dst[432..479], 1 BF16 pack + 1 FP32 pack!
        pf_vec_unpack_f32(mx_l1, 12u, 384u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        for (uint32_t ql = 0u; ql < 3u; ++ql) {
            for (uint32_t b = 0u; b < 4u; ++b) {
                const uint32_t qoff = ql * 16u + b * 4u;
                for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                    for (uint32_t kc = 0u; kc < n_kc; ++kc) {
                        const uint32_t sr = kc * 48u + qoff + eo;
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, sr));
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 384u + qoff + eo));
                        TTI_SFPADD(10u, 0u, 1u, 0u, 2u);
                        pf_sfpu_exp_neg_replayed();
                        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, sr));
                        if (kc == 0u) {
                            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 432u + qoff + eo));
                        } else {
                            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 432u + qoff + eo));
                            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 432u + qoff + eo));
                        }
                    }
                }
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 432u + qoff));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 432u + qoff + 2u));
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                pf_vec_hreduce8_lreg0();
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 432u + qoff));
            }
        }
        pf_vec_set_pack_fmt(true);
        pf_vec_pack(0u, tot_blk, p_hf); // Packs ALL `n_kc * 48` rows BF16 in ONE shot!
        wait_tensix(WAIT_PACK);
        pf_vec_set_pack_fmt(false);
        pf_vec_pack(432u, 12u, red_l1);
        wait_tensix(WAIT_PACK);
        FENCE();
        const auto *lsr = (const float *)red_l1;
        for (uint32_t ql = 0u; ql < 3u; ++ql) {
            const uint32_t qh = hf * 3u + ql;
            for (uint32_t r = 0u; r < 16u; ++r)
                l_cur[qh][r] = l_cur[qh][r] * alpha_out[qh][r] + lsr[(ql * 16u + r) * 16u];
        }
    }
}

// 32-lane SFPU + TTI_REPLAY `acc[2 hf][16 d][48 q][16] = acc * alpha[6][16] + dO[2 hf][16 d][48 q][16]`!
[[maybe_unused, gnu::noinline]] static void pf_qsa_sfpu_acc_update_6h(uint32_t acc_l1, uint32_t do_l1, uint32_t al_l1,
                                                        const float alpha[6][16]) {
    pf_vec_setup(false);
    TTI_REPLAY(0u, 10u, 0u, 1u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 128u);
    TTI_SFPLOAD(2u, 3u, 0u, 64u);
    TTI_SFPMAD(0u, 1u, 2u, 0u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(0u, 3u, 0u, 2u);
    TTI_SFPLOAD(1u, 3u, 0u, 130u);
    TTI_SFPLOAD(2u, 3u, 0u, 66u);
    TTI_SFPMAD(0u, 1u, 2u, 0u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, 2u);
    TTI_REPLAY(10u, 10u, 0u, 1u);
    TTI_SFPLOAD(0u, 3u, 0u, 192u);
    TTI_SFPLOAD(1u, 3u, 0u, 128u);
    TTI_SFPLOAD(2u, 3u, 0u, 256u);
    TTI_SFPMAD(0u, 1u, 2u, 0u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, 192u);
    TTI_SFPLOAD(0u, 3u, 0u, 194u);
    TTI_SFPLOAD(1u, 3u, 0u, 130u);
    TTI_SFPLOAD(2u, 3u, 0u, 258u);
    TTI_SFPMAD(0u, 1u, 2u, 0u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, 194u);

    for (uint32_t hf = 0u; hf < 2u; ++hf) {
        auto *af = (float *)al_l1;
        for (uint32_t ql = 0u; ql < 3u; ++ql)
            for (uint32_t r = 0u; r < 16u; ++r) {
                const float a = alpha[hf * 3u + ql][r];
                float *row = af + (ql * 16u + r) * 16u;
                for (uint32_t l = 0u; l < 16u; ++l)
                    row[l] = a;
            }
        FENCE_L1();
        pf_vec_unpack_f32(al_l1, 12u, 128u); // Dst[128..175] = 48 rows of alpha for all 3 stacked Q-heads!
        wait_tensix(WAIT_UNPACK0);
        const uint32_t a_hf = acc_l1 + hf * 49152u, d_hf = do_l1 + hf * 49152u;
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            const uint32_t da = (dt & 1u) ? 192u : 0u, dd = (dt & 1u) ? 256u : 64u;
            if (dt >= 2u) TTI_STALLWAIT(STALL_UNPACK, WAIT_PACK);
            pf_vec_unpack_f32(a_hf + dt * 3072u, 12u, da);
            pf_vec_unpack_f32(d_hf + dt * 3072u, 12u, dd);
            TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            const uint32_t r_st = (dt & 1u) ? 10u : 0u;
            for (uint32_t b = 0u; b < 12u; ++b) {
                tensix_instruction(TT_OP_REPLAY(r_st, 10u, 0u, 0u));
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            pf_vec_pack(da, 12u, a_hf + dt * 3072u);
        }
        wait_tensix(WAIT_PACK);
    }
    FENCE();
}

struct PfQsaFlashDiag {
    uint32_t c_kv_w, c_unp, c_tr, c_qk, c_sm, c_pv, c_acc, c_gt;
};
inline PfQsaFlashDiag g_qsa_diag{};

[[gnu::noinline, gnu::optimize("O2")]] static uint32_t pf_qsa_union_sel(uint32_t pos0, uint32_t t0, uint32_t nt,
                                                                        uint32_t end_blk, uint32_t sel_l1,
                                                                        uint16_t *bmap, uint16_t *ublk,
                                                                        uint16_t *umsk) {
    uint32_t n_u = 0u;
    for (uint32_t r = 0u; r < nt; ++r) {
        const uint32_t p = pos0 + t0 + r, qb_r = p >> 2;
        const uint16_t bit = uint16_t(1u << r);
        if (qb_r <= TT_Q38_IDX_TOP_BLOCKS) {
            for (uint32_t b = 0u; b <= qb_r && b < end_blk; ++b) {
                if (bmap[b] == 0u) ublk[n_u++] = uint16_t(b);
                bmap[b] |= bit;
            }
        } else {
            const auto *sl = (const uint16_t *)(sel_l1 + r * 1024u);
            for (uint32_t i = 0u; i < TT_Q38_IDX_TOP_BLOCKS; ++i) {
                const uint32_t b = sl[i];
                const uint16_t prev = bmap[b];
                if (prev == 0u) ublk[n_u++] = uint16_t(b);
                bmap[b] = prev | bit;
            }
            if (qb_r < end_blk) {
                if (bmap[qb_r] == 0u) ublk[n_u++] = uint16_t(qb_r);
                bmap[qb_r] |= bit;
            }
        }
    }
    for (uint32_t i = 0u; i < n_u; ++i) {
        const uint32_t b = ublk[i];
        umsk[i] = bmap[b];
        bmap[b] = 0u;
    }
    return n_u;
}

[[gnu::noinline, gnu::optimize("O2")]] static void pf_qsa_build_msk(uint32_t msk_l1, const uint16_t *ublk,
                                                                    const uint16_t *umsk, uint32_t i0, uint32_t nb,
                                                                    uint32_t n_kc, uint32_t tok_sz, uint32_t nt,
                                                                    uint32_t p_base) {
    auto *mp = (uint32_t *)msk_l1;
    constexpr uint32_t kNegInf = 0xF1900000u;
    const uint32_t mk_stride = tok_sz * 16u;
    for (uint32_t kc = 0u; kc < n_kc; ++kc) {
        uint32_t *mk = mp + kc * mk_stride;
        for (uint32_t b4 = 0u; b4 < 4u; ++b4) {
            const uint32_t bi = kc * 4u + b4;
            if (bi >= nb) {
                for (uint32_t r = 0u; r < tok_sz; ++r) {
                    uint32_t *dst = mk + r * 16u + b4 * 4u;
                    dst[0] = dst[1] = dst[2] = dst[3] = kNegInf;
                }
                continue;
            }
            const uint32_t m16 = umsk[i0 + bi], bp0 = uint32_t(ublk[i0 + bi]) * 4u;
            if (bp0 + 3u <= p_base) {
                for (uint32_t r = 0u; r < tok_sz; ++r) {
                    const uint32_t v = (m16 & (1u << r)) ? 0u : kNegInf;
                    uint32_t *dst = mk + r * 16u + b4 * 4u;
                    dst[0] = dst[1] = dst[2] = dst[3] = v;
                }
            } else {
                for (uint32_t r = 0u; r < tok_sz; ++r) {
                    uint32_t *dst = mk + r * 16u + b4 * 4u;
                    const uint32_t qp = p_base + r;
                    if (r >= nt || !(m16 & (1u << r)) || bp0 > qp) {
                        dst[0] = dst[1] = dst[2] = dst[3] = kNegInf;
                    } else if (bp0 + 3u <= qp) {
                        dst[0] = dst[1] = dst[2] = dst[3] = 0u;
                    } else {
                        dst[0] = 0u;
                        dst[1] = (bp0 + 1u <= qp) ? 0u : kNegInf;
                        dst[2] = (bp0 + 2u <= qp) ? 0u : kNegInf;
                        dst[3] = (bp0 + 3u <= qp) ? 0u : kNegInf;
                    }
                }
            }
        }
    }
    FENCE_L1();
}

// Phase 2b: GQA 6:1 Shared B_kv=128 + m_rows=48 Hardware Flash-Prefill SDPA!
[[gnu::noinline]] static void pf_qsa_flash_sdpa(const PfLayerDesc &ld, const PfScratchDesc &sc, uint32_t pos0,
                                                uint32_t seq_len, uint32_t valid_len, uint32_t tail_ch = 0u) {
    if (g_cfg.is_root) g_qsa_diag = {};
    const uint32_t w = g_cfg.core_idx, nw = g_cfg.num_cores;
#if defined(TT_PF_WITH_FLASH_PROBE)
    const uint32_t fp_t0 = wall_clock_lo();
    uint32_t fp_union = 0u, fp_kvw = 0u, fp_tiles = 0u;
#endif
    const uint32_t n_qb = seq_len >> 4, qb_per_ch = (n_qb + 7u) >> 3;
    const uint32_t end_pos = pos0 + valid_len, end_blk = end_pos >> 2;

    const uint32_t q_l1 = TT_PF_L1_ARENA_ADDR;               // 48 KB: [2 hf][16 d][48 q][16 BF16]
    const uint32_t acc_l1 = TT_PF_L1_ARENA_ADDR + 0x00C000u; // 96 KB: [2 hf][16 d][48 q][16 F32]
    const uint32_t kv_raw = TT_PF_L1_ARENA_ADDR + 0x024000u; // 144 KB: 2 x 72 KB (32 KV blks/slot!)
    const uint32_t sm_state_l1 = TT_PF_L1_ARENA_ADDR + 0x048000u; // 18 KB: m_l1(6K) + al_l1(6K) + red_l1(6K)
    const uint32_t kt_l1 = TT_PF_L1_ARENA_ADDR + 0x068000u;  // 64 KB: [8 kc][16 d][16 kv][16]
    const uint32_t vt_l1 = TT_PF_L1_ARENA_ADDR + 0x078000u;  // 64 KB: [16 d][8 kc][16 kv][16] (stride 4096 B!)
    const uint32_t s_f32 = TT_PF_L1_ARENA_ADDR + 0x088000u;  // 48 KB: [2 hf][8 kc][48 q][16 F32]
    const uint32_t p_bf16 = TT_PF_L1_ARENA_ADDR + 0x094000u; // 24 KB: [2 hf][8 kc][48 q][16 BF16]
    const uint32_t do_f32 = TT_PF_L1_ARENA_ADDR + 0x09A000u; // 96 KB: [2 hf][16 d][48 q][16 F32]
    const uint32_t msk_l1 = TT_PF_L1_ARENA_ADDR + 0x0B2000u; // 8 KB: shared [8 kc][16][16] mask
    const uint32_t tmp_l1 = TT_PF_L1_ARENA_ADDR + 0x0B4000u; // 8 KB: SFPU scratch
    const uint32_t tail_l1 = TT_PF_L1_ARENA_ADDR + 0x0B6000u;// 10,240 B: final QsaTail
    const uint32_t sel_l1 = TT_PF_L1_ARENA_ADDR + 0x0B9000u; // 16 KB: Top-512 lists
    const uint32_t u_blk_l1 = TT_PF_L1_ARENA_ADDR + 0x0BD000u;// 16 KB
    const uint32_t u_msk_l1 = TT_PF_L1_ARENA_ADDR + 0x0C1000u;// 16 KB
    const uint32_t bmap_l1 = TT_PF_L1_ARENA_ADDR + 0x0C5000u; // 128 KB (ends 0x0E5000 << 0x130000!)

    if ((end_pos & 3u) != 0u) {
        if (g_cfg.is_root) {
            noc_read_sync(g_cfg.dram_noc0[tail_ch & 7u], ld.aux_state_addr, tail_l1, sizeof(PfQsaTail));
            mcast_all(tail_l1, tail_l1, sizeof(PfQsaTail));
        }
        pf_sync_chip();
    }
    auto *ublk = (uint16_t *)u_blk_l1;
    auto *umsk = (uint16_t *)u_msk_l1;
    auto *bmap = (uint16_t *)bmap_l1;
    if (end_pos > TT_Q38_IDX_BUDGET)
        for (uint32_t b = 0u; b <= end_blk && b < 65536u; ++b)
            bmap[b] = 0u;

    auto run_tile = [&](uint32_t tile_idx, uint32_t mode) {
        const bool is_qb4 = (mode == 2u), is_qb8 = (mode == 1u), is_1hf = (mode != 0u);
        const uint32_t tok_sz = is_qb4 ? 4u : (is_qb8 ? 8u : 16u), n_hf = is_1hf ? 1u : 2u;
        const uint32_t m_rows = is_qb4 ? 24u : 48u;
        const uint32_t t0 = is_qb4 ? (tile_idx << 2) : (is_qb8 ? (tile_idx << 3) : (tile_idx << 4));
        const uint32_t qb = is_qb4 ? (tile_idx >> 2) : (is_qb8 ? (tile_idx >> 1) : tile_idx);
        const uint32_t sub_off = is_qb4 ? ((tile_idx & 3u) << 2) : (is_qb8 ? ((tile_idx & 1u) << 3) : 0u);
        if (t0 >= valid_len) {
            // Zero padding slice in `sc.sub_in_addr` so downstream `out_proj` / GR never sees uninitialized NaN/Inf!
            const uint32_t gm = qb >> 2, r0 = (qb & 3u) * 16u + sub_off, face_b = tok_sz * 32u;
            const uint32_t gm_sub = sc.sub_in_addr + (gm >> 3) * (24u * TT_MM_BF16_BLOCK_BYTES);
            auto *zp = (uint32_t *)do_f32;
            for (uint32_t u = 0u; u < face_b / 4u; ++u) zp[u] = 0u;
            FENCE_L1();
            uint32_t infl = 0u;
            for (uint32_t s = 0u; s < 96u; ++s) {
                const uint32_t gn = s >> 2, fc = s & 3u;
                noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[gm & 7u], gm_sub + gn * 8192u + (fc * 64u + r0) * 32u,
                                   do_f32, face_b, ID_OUT_WR, true, w & 3u);
                if (++infl == 8u) { noc_wait_id(NOC1_BASE, ID_OUT_WR); infl = 0u; }
            }
            noc_wait_id(NOC1_BASE, ID_OUT_WR);
            return;
        }
        const uint32_t nt = (valid_len - t0 < tok_sz) ? (valid_len - t0) : tok_sz;
        const uint32_t seg_u = g_pack.active ? (t0 / g_pack.seg_len) : 0u;
        const uint32_t t0_u = g_pack.active ? (t0 - seg_u * g_pack.seg_len) : t0;
        const uint32_t end_blk_u = g_pack.active ? ((pos0 + g_pack.seg_len) >> 2) : end_blk;
        const uint32_t kv_base_u = ld.state_addr + (g_pack.active ? g_pack.uslot[seg_u] * ld.state_slot_stride : 0u);
        const uint32_t max_p = pos0 + t0_u + nt - 1u, max_q_blk = max_p >> 2;
        // Read 2 stacked Q halves (`2 x 24 KB`): DIRECT into `q_l1` for `qb16` (ZERO 48 KB scalar copy!), `do_f32` for `qb4/qb8`!
        const uint32_t q_dst = is_1hf ? do_f32 : q_l1;
        for (uint32_t hf = 0u; hf < 2u; ++hf)
            noc_read_chunked(g_cfg.dram_noc0[qb & 7u],
                             sc.aux_work_addr + kQsaQNormOff + ((hf * qb_per_ch) + (qb >> 3)) * 24576u,
                             q_dst + hf * 24576u, 24576u, ID_AUX0, (w + hf) & 3u);

        uint32_t n_u = 0u;
        const bool is_dense = (max_q_blk <= TT_Q38_IDX_TOP_BLOCKS);
        if (is_dense) {
            const uint32_t lim = (max_q_blk < end_blk_u) ? (max_q_blk + 1u) : end_blk_u;
            for (uint32_t b = 0u; b < lim; ++b) {
                uint16_t m = 0u;
                for (uint32_t r = 0u; r < nt; ++r)
                    if ((pos0 + t0_u + r) >= b * 4u)
                        m |= uint16_t(1u << r);
                if (m) { ublk[n_u] = uint16_t(b); umsk[n_u++] = m; }
            }
        } else {
            uint32_t infl = 0u;
            for (uint32_t r = 0u; r < nt; ++r)
                if (((pos0 + t0_u + r) >> 2) > TT_Q38_IDX_TOP_BLOCKS) {
                    const uint32_t t = t0 + r;
                    noc_read_async(g_cfg.dram_noc0[t & 7u], pf_qsa_sel_dram_addr(sc.aux_work_addr, seq_len, t),
                                   sel_l1 + r * 1024u, 1024u, ID_AUX1, r & 3u);
                    if (++infl == 8u) { noc_wait_id(NOC0_BASE, ID_AUX1); infl = 0u; }
                }
            noc_wait_id(NOC0_BASE, ID_AUX1);
            n_u = pf_qsa_union_sel(pos0, t0_u, nt, end_blk_u, sel_l1, bmap, ublk, umsk);
        }
#if defined(TT_PF_WITH_FLASH_PROBE)
        fp_union += n_u;
        ++fp_tiles;
#endif
        noc_wait_id(NOC0_BASE, ID_AUX0);
        if (is_1hf) {
            const uint32_t q_u32 = tok_sz * 8u, q_b = q_u32 * 4u, dt_b = q_b * 6u;
            for (uint32_t dt = 0u; dt < 16u; ++dt)
                for (uint32_t hf = 0u; hf < 2u; ++hf)
                    for (uint32_t ql = 0u; ql < 3u; ++ql) {
                        const auto *sp = (const uint32_t *)(do_f32 + hf * 24576u + dt * 1536u + ql * 512u + sub_off * 32u);
                        auto *dp = (uint32_t *)(q_l1 + dt * dt_b + (hf * 3u + ql) * q_b);
                        for (uint32_t u = 0u; u < q_u32; ++u) dp[u] = sp[u];
                    }
        }

        float l_cur[6][16];
        for (uint32_t qh = 0u; qh < 6u; ++qh)
            for (uint32_t r = 0u; r < tok_sz; ++r) l_cur[qh][r] = 0.0f;
        auto *m_init_u = (uint32_t *)sm_state_l1;
        for (uint32_t i = 0u; i < n_hf * 768u; ++i) m_init_u[i] = 0xF1900000u; // -1.4e30f!
        if (n_u == 0u) {
            auto *acc_u = (uint32_t *)acc_l1;
            for (uint32_t i = 0u; i < n_hf * 12288u; ++i) acc_u[i] = 0u;
        }
        FENCE_L1();

        constexpr uint32_t kSlotStride = 0x012000u;
        // Stripe <= 32 KV reads across 4 IDs/slot (0..3 for slot 0, 4..7 for slot 1 -> <= 8/ID, all 32 concurrent!).
        auto issue_kv32 = [&](uint32_t i0, uint32_t dst_l1, uint32_t sl_id) {
            const uint32_t nb = (n_u - i0 < 32u) ? (n_u - i0) : 32u;
            const uint32_t j_off = (w * 7u) % nb;
            const uint32_t id_base = sl_id * 4u;
            for (uint32_t k = 0u; k < nb; ++k) {
                const uint32_t j = (j_off + k < nb) ? (j_off + k) : (j_off + k - nb);
                const uint32_t b = ublk[i0 + j];
                noc_read_async(g_cfg.dram_noc0[b & 7u], kv_base_u + (b >> 3) * TT_Q38_KV_BFP8_BLK_BYTES,
                               dst_l1 + j * TT_Q38_KV_BFP8_BLK_BYTES, TT_Q38_KV_BFP8_BLK_BYTES, id_base + (k >> 3),
                               j & 3u);
            }
        };
        auto wait_kv32 = [&](uint32_t sl_id, uint32_t nb) {
            const uint32_t id_base = sl_id * 4u, n_id = (nb + 7u) >> 3;
            for (uint32_t d = 0u; d < n_id; ++d) noc_wait_id(NOC0_BASE, id_base + d);
        };
        if (n_u > 0u) issue_kv32(0u, kv_raw, 0u);
        for (uint32_t i0 = 0u; i0 < n_u; i0 += 32u) {
            const uint32_t sl = (i0 >> 5) & 1u, nb = (n_u - i0 < 32u) ? (n_u - i0) : 32u, n_kc = (nb + 3u) >> 2;
            const uint32_t cur_kv = kv_raw + sl * kSlotStride;
            const uint32_t tk0 = wall_clock_lo();
            wait_kv32(sl, nb);
            const uint32_t tk1 = wall_clock_lo();
#if defined(TT_PF_WITH_FLASH_PROBE)
            fp_kvw += tk1 - tk0;
#endif
            pf_qsa_fused_kv_tr_setup(i0 == 0u);
            for (uint32_t kc = 0u; kc < n_kc; ++kc) {
                const uint32_t nb_k = (nb - kc * 4u < 4u) ? (nb - kc * 4u) : 4u;
                const uint32_t kv_kc = cur_kv + kc * 4u * TT_Q38_KV_BFP8_BLK_BYTES;
                pf_qsa_fused_kv_tr_kc(kv_kc, 0u, nb_k, kt_l1 + kc * 8192u, 512u, 0u, kc > 0u);
                pf_qsa_fused_kv_tr_kc(kv_kc, TT_Q38_KV_BFP8_HALF_BYTES, nb_k, vt_l1 + kc * 512u, 4096u, 1u, kc > 0u);
            }
            wait_tensix(WAIT_PACK);
            cfg(15u, 0u); // Clear Zdst_stride before TRISC2 packs!
            const uint32_t tk2 = wall_clock_lo();
            const uint32_t tk3 = tk2;
            pf_bf16_mm_setup_trisc_cfg(m_rows, true, i0 == 0u);
            // Keep Q@K^T at HiFi2 (phases=2) for exact softmax logits!
            const auto q_qk = pf_bf16_mm_trisc_launch(q_l1, kt_l1, s_f32, n_hf, 2u, n_kc, 16u, m_rows,
                                                       is_qb4 ? 12u : 24u, is_qb4 ? 12u : 24u, 32u);

            const bool all_unmasked = is_dense && (nb == 32u) && (nt == tok_sz) && ((i0 + 32u) * 4u <= pos0 + t0_u);
            if (!all_unmasked) {
                pf_qsa_build_msk(msk_l1, ublk, umsk, i0, nb, n_kc, tok_sz, nt, pos0 + t0_u);
            }
            // Overlap next slab's 32 KV DRAM reads behind `q_qk + q_sm + q_pv` (hides serial BRISC NoC launch!).
            if (i0 + 32u < n_u) issue_kv32(i0 + 32u, kv_raw + (sl ^ 1u) * kSlotStride, sl ^ 1u);
            pf_bf16_mm_trisc_wait(q_qk);
            const uint32_t tk4 = wall_clock_lo();
            // Zero BRISC cfg stall: `run_qsa_sm_trisc0` configures FP32 Unpack0 directly on TRISC0!
            const uint32_t sm_a0 = ((is_qb4 ? 1u : 0u) << 10) | ((is_qb8 ? 1u : 0u) << 9) |
                                   ((all_unmasked ? 1u : 0u) << 8) | n_kc;
            const PfQsaTriscSeq q_sm = {
                trisc_issue(0u, TT_MM_TRISC_QSA_SM, s_f32, p_bf16, msk_l1, sm_state_l1, sm_a0),
                trisc_issue(1u, TT_MM_TRISC_QSA_SM, s_f32, p_bf16, msk_l1, sm_state_l1, sm_a0),
                trisc_issue(2u, TT_MM_TRISC_QSA_SM, s_f32, p_bf16, msk_l1, sm_state_l1, sm_a0),
            };
            pf_bf16_mm_trisc_wait(q_sm);
            const uint32_t tk5 = wall_clock_lo();
            PfQsaTriscSeq q_pv{};
            if (i0 == 0u) {
                pf_bf16_mm_setup_trisc_cfg(m_rows, false, false);
                // Slab 0: acc is 0 -> P @ V (HiFi2 needed for 7b BF16 P in SrcB!) writes DIRECTLY into `acc_l1`!
                q_pv = pf_bf16_mm_trisc_launch(p_bf16, vt_l1, acc_l1, n_hf, 2u, 16u, n_kc, m_rows,
                                               is_qb4 ? 6u : 12u, is_qb4 ? 24u : 48u, 16u);
            } else {
                // Slab > 0: Zero BRISC cfg stall! `run_qsa_acc_trisc0` handles FP32->BF16 Unpack0 directly!
                const uint32_t pv_a4 = ((is_qb4 ? 1u : 0u) << 24) | (n_hf << 16) | (n_kc << 8) | 2u;
                q_pv = {
                    trisc_issue(0u, TT_MM_TRISC_QSA_ACC, p_bf16, vt_l1, acc_l1, sm_state_l1 + 6144u, pv_a4),
                    trisc_issue(1u, TT_MM_TRISC_QSA_ACC, p_bf16, vt_l1, acc_l1, sm_state_l1 + 6144u, pv_a4),
                    trisc_issue(2u, TT_MM_TRISC_QSA_ACC, p_bf16, vt_l1, acc_l1, sm_state_l1 + 6144u, pv_a4),
                };
            }
            {
                const auto *alf = (const float *)(sm_state_l1 + 6144u);
                const auto *rdf = (const float *)(sm_state_l1 + 12288u);
                if (is_1hf) {
                    for (uint32_t qh = 0u; qh < 6u; ++qh)
                        for (uint32_t r = 0u; r < tok_sz; ++r) {
                            const uint32_t ri = (qh * tok_sz + r) * 16u;
                            l_cur[qh][r] = l_cur[qh][r] * alf[ri] + rdf[ri];
                        }
                } else {
                    for (uint32_t hf = 0u; hf < 2u; ++hf)
                        for (uint32_t ql = 0u; ql < 3u; ++ql) {
                            const uint32_t qh = hf * 3u + ql;
                            for (uint32_t r = 0u; r < 16u; ++r) {
                                const uint32_t ri = (hf * 48u + ql * 16u + r) * 16u;
                                l_cur[qh][r] = l_cur[qh][r] * alf[ri] + rdf[ri];
                            }
                        }
                }
            }
            pf_bf16_mm_trisc_wait(q_pv);
            const uint32_t tk6 = wall_clock_lo();
            const uint32_t tk7 = tk6;
#if !defined(TT_PF_WITH_FLASH_PROBE) // the probe build keeps its room for the per-core counters; QSA_TEST's diag is not used there
            if (g_cfg.is_root) {
                g_qsa_diag.c_kv_w += tk1 - tk0;
                g_qsa_diag.c_unp += tk2 - tk1;
                g_qsa_diag.c_tr += tk3 - tk2;
                g_qsa_diag.c_qk += tk4 - tk3;
                g_qsa_diag.c_sm += tk5 - tk4;
                g_qsa_diag.c_pv += tk6 - tk5;
                g_qsa_diag.c_acc += tk7 - tk6;
            }
#else
            (void)tk2; (void)tk3; (void)tk4; (void)tk5; (void)tk6; (void)tk7;
#endif
        }

        // Trailing `< 4` tokens in `QsaTail` (ONLY final tile when `end_pos & 3` != 0!)
        const uint32_t tail_n = end_pos & 3u;
        if (tail_n > 0u && max_p >= end_blk * 4u) {
            const auto *ft = (const PfQsaTail *)tail_l1;
            const auto *mf_st = (const float *)sm_state_l1;
            for (uint32_t qh = 0u; qh < 6u; ++qh) {
                const uint32_t hf = qh / 3u, ql = qh - hf * 3u;
                for (uint32_t r = 0u; r < nt; ++r) {
                    const uint32_t qp = pos0 + t0 + r;
                    if (qp < end_blk * 4u) continue;
                    const uint32_t n_vis = qp - end_blk * 4u + 1u;
                    const uint32_t m_idx = is_1hf ? (qh * tok_sz + r) : (hf * 48u + ql * 16u + r);
                    const float m_old = mf_st[m_idx * 16u];
                    float qv[256], ts[4], mx = m_old;
                    for (uint32_t dt = 0u; dt < 16u; ++dt) {
                        const uint32_t q_off = is_1hf ? (dt * (tok_sz * 192u) + qh * (tok_sz * 32u) + r * 32u)
                                                      : (hf * 24576u + dt * 1536u + ql * 512u + r * 32u);
                        const auto *qp_b = (const uint16_t *)(q_l1 + q_off);
                        for (uint32_t l = 0u; l < 16u; ++l) qv[dt * 16u + l] = q38_bf16_to_f32(qp_b[l]);
                    }
                    for (uint32_t s = 0u; s < n_vis; ++s) {
                        float d = 0.0f;
                        for (uint32_t i = 0u; i < 256u; ++i) d += qv[i] * ft->k[s][i];
                        ts[s] = d; // Q already has exact 0.0625 = 2^-4 folded in!
                        if (ts[s] > mx) mx = ts[s];
                    }
                    const float al = (m_old > -1e29f) ? q38_expf(m_old - mx) : 0.0f;
                    float pw[4], ls = l_cur[qh][r] * al;
                    for (uint32_t s = 0u; s < n_vis; ++s) {
                        pw[s] = q38_expf(ts[s] - mx);
                        ls += pw[s];
                    }
                    for (uint32_t dt = 0u; dt < 16u; ++dt) {
                        const uint32_t a_off = is_1hf ? (dt * (tok_sz * 384u) + qh * (tok_sz * 64u) + r * 64u)
                                                      : (hf * 49152u + dt * 3072u + ql * 1024u + r * 64u);
                        auto *ap = (float *)(acc_l1 + a_off);
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            float v = ap[l] * al;
                            for (uint32_t s = 0u; s < n_vis; ++s) v += pw[s] * ft->v[s][dt * 16u + l];
                            ap[l] = v;
                        }
                    }
                    l_cur[qh][r] = ls;
                }
            }
            FENCE_L1();
        }

        // Fused double-buffered 32-lane SFPU `(acc * inv_l) * sigmoid(Gate)` -> write all 6 Q-heads to `sub_in_addr`!
        const uint32_t gm = qb >> 2, r0 = (qb & 3u) * 16u + sub_off, face_b = tok_sz * 32u;
        const uint32_t gm_proj = sc.proj_out_addr + (gm >> 3) * (66u * TT_MM_BF16_BLOCK_BYTES);
        const uint32_t gm_sub = sc.sub_in_addr + (gm >> 3) * (24u * TT_MM_BF16_BLOCK_BYTES);
        const uint32_t gate_l1 = kv_raw, out_bf_l1 = do_f32;
        const uint32_t nb_f = tok_sz >> 2; // 1 for qb4, 2 for qb8, 4 for qb16
        auto issue_gate_rd = [&](uint32_t qh, uint32_t dst_g, uint32_t sl_id) {
            const uint32_t id_base = sl_id * 2u;
            for (uint32_t f = 0u; f < 16u; ++f) {
                const uint32_t s = 96u + qh * 16u + f, gn = s >> 2, fc = s & 3u;
                noc_read_async(g_cfg.dram_noc0[gm & 7u], gm_proj + gn * 8192u + (fc * 64u + r0) * 32u,
                               dst_g + f * face_b, face_b, id_base + (f >> 3), (w + f) & 3u);
            }
        };
        issue_gate_rd(0u, gate_l1, 0u);
        pf_vec_setup(true);
        pf_sfpu_load_sigmoid_lut();
        for (uint32_t qh = 0u; qh < 6u; ++qh) {
            const uint32_t hf = qh / 3u, ql = qh - hf * 3u, sl = qh & 1u;
            const uint32_t cur_g = gate_l1 + sl * 8192u, cur_o = out_bf_l1 + sl * 8192u;
            const uint32_t wr_id = sl ? ID_OUT_WR : (ID_OUT_WR - 1u);
            if (qh + 1u < 6u) issue_gate_rd(qh + 1u, gate_l1 + (sl ^ 1u) * 8192u, sl ^ 1u);
            auto *ilf = (float *)tmp_l1;
            for (uint32_t r = 0u; r < tok_sz; ++r) {
                const float inv_l = (r < nt && l_cur[qh][r] > 0.0f) ? q38_recipf(l_cur[qh][r]) : 0.0f;
                float *row = ilf + r * 16u;
                row[0] = row[1] = row[2] = row[3] = row[4] = row[5] = row[6] = row[7] = inv_l;
                row[8] = row[9] = row[10] = row[11] = row[12] = row[13] = row[14] = row[15] = inv_l;
            }
            FENCE_L1();
            noc_wait_id(NOC0_BASE, sl * 2u);
            noc_wait_id(NOC0_BASE, sl * 2u + 1u);
            if (qh >= 2u) noc_wait_id(NOC1_BASE, wr_id);
            pf_vec_restore_f32_unpack();
            pf_vec_unpack_f32(tmp_l1, nb_f, 128u);
            // Single-pass FP32 unpack of ALL 16 acc faces into Dst[192..192+16*tok_sz) -> deletes 7/8 cfg switches/head!
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint32_t a_off = is_1hf ? (j * (tok_sz * 384u) + qh * (tok_sz * 64u))
                                              : (hf * 49152u + j * 3072u + ql * 1024u);
                pf_vec_unpack_f32(acc_l1 + a_off, nb_f, 192u + j * tok_sz);
            }
            wait_tensix(WAIT_UNPACK0);
            for (uint32_t dt = 0u; dt < 16u; dt += 4u) {
                const uint32_t psl = (dt >> 2) & 1u, dg = psl ? 448u : 0u, da = 192u + dt * tok_sz;
                if (dt >= 8u) TTI_STALLWAIT(STALL_MATH | STALL_UNPACK, WAIT_SFPU | WAIT_PACK);
                if (dt == 0u) pf_vec_unpack_bf16(cur_g, 4u * tok_sz, dg);
                else pf_vec_unpack_bf16_fast(cur_g + dt * face_b, 4u * tok_sz, dg);
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    for (uint32_t b = 0u; b < nb_f; ++b) {
                        const uint32_t off = sub * tok_sz;
                        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, dg + off)); pf_sfpu_sigmoid_lut_l3();
                        tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, da + off)); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
                        TTI_SFPLOAD(7u, 3u, 0u, 128u); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
                        tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, dg + off));
                        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, dg + off + 2u)); pf_sfpu_sigmoid_lut_l3();
                        tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, da + off + 2u)); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
                        TTI_SFPLOAD(7u, 3u, 0u, 130u); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
                        tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, dg + off + 2u));
                        TTI_INCRWC(0u, 4u, 0u, 0u);
                    }
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                }
                pf_vec_pack(dg, 4u * nb_f, cur_o + dt * face_b);
            }
            wait_tensix(WAIT_PACK);
            FENCE();
            for (uint32_t f = 0u; f < 16u; ++f) {
                const uint32_t s = qh * 16u + f, gn = s >> 2, fc = s & 3u;
                noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[gm & 7u], gm_sub + gn * 8192u + (fc * 64u + r0) * 32u,
                                   cur_o + f * face_b, face_b, wr_id, true, (w + f) & 3u);
            }
        }
        noc_wait_id(NOC1_BASE, ID_OUT_WR);
        noc_wait_id(NOC1_BASE, ID_OUT_WR - 1u);
    };

    // Zero-skew equal-time hybrid dispatch on 120-core `T = 4096`:
    // - `pos0 = 4096..8191` (`8K` Chunk 1): `w < 64` -> `2 qb16 (0..2047) + 1 qb4 (2048..2303)`, `w >= 64` -> `2 qb16 (2304..4095)`!
    // - `pos0 >= 8192`: `w < 64` -> `2 qb8 (0..1023) + 5 qb4 (1024..2303)`, `w >= 64` -> `8 qb4 (2304..4095)`.
    constexpr uint32_t kQb8StartPos = 4096u;
    constexpr uint32_t kQb4StartPos = 8192u;
    if (nw == 120u && seq_len == 4096u && pos0 >= kQb8StartPos && pos0 < kQb4StartPos) {
        if (w < 64u) {
            run_tile(63u - w, 2u);  // t = 0..255 (64 qb4, snake-paired)
            run_tile(16u + w, 0u);  // t = 256..1279 (64 qb16)
            run_tile(143u - w, 0u); // t = 1280..2303 (64 qb16)
        } else {
            const uint32_t wl = w - 64u;
            run_tile(144u + wl, 0u); // t = 2304..3199 (56 qb16)
            run_tile(255u - wl, 0u); // t = 3200..4095 (56 qb16, snake-paired)
        }
    } else if (nw == 120u && seq_len == 4096u && pos0 >= kQb4StartPos) {
        if (w < 64u) {
            run_tile(w, 1u);
            run_tile(127u - w, 1u);
            for (uint32_t k = 0u; k < 5u; ++k) run_tile(256u + k * 64u + ((k & 1u) ? (63u - w) : w), 2u);
        } else {
            const uint32_t wl = w - 64u;
            for (uint32_t k = 0u; k < 8u; ++k) run_tile(576u + k * 56u + ((k & 1u) ? (55u - wl) : wl), 2u);
        }
    } else {
        uint32_t n_qb16 = 0u, n_qb8_end = 0u;
        if (pos0 < kQb8StartPos) {
            n_qb16 = (kQb8StartPos - pos0) >> 4;
            if (n_qb16 > n_qb) n_qb16 = n_qb;
        }
        if (pos0 < kQb4StartPos) {
            n_qb8_end = (kQb4StartPos - pos0) >> 3;
            if (n_qb8_end > (seq_len >> 3)) n_qb8_end = seq_len >> 3;
        }
        if (n_qb16 > 0u) {
            const uint32_t rem = n_qb16 % nw;
            uint32_t lo = rem, hi = n_qb16, it = 0u;
            while (lo < hi) {
                const uint32_t qb = ((it & 1u) == 0u) ? (hi - 1u - w) : (lo + w);
                run_tile(qb, 0u);
                if ((it & 1u) == 0u) hi -= nw; else lo += nw;
                ++it;
            }
            if (w < rem) run_tile(w, 0u);
        }
        const uint32_t qb8_0 = n_qb16 << 1, w_sp = nw - 1u - w;
        for (uint32_t qb8 = qb8_0 + w_sp; qb8 < n_qb8_end; qb8 += nw)
            run_tile(qb8, 1u);
        const uint32_t qb4_0 = (n_qb8_end > qb8_0 ? n_qb8_end : qb8_0) << 1, qb4_end = seq_len >> 2;
        for (uint32_t qb4 = qb4_0 + w_sp; qb4 < qb4_end; qb4 += nw)
            run_tile(qb4, 2u);
    }
#if defined(TT_PF_WITH_FLASH_PROBE)
    if (g_flash_probe_layer < TT_PF_FLASH_PROBE_LAYERS) {
        auto *fp = (volatile PfFlashProbe *)(TT_PF_FLASH_PROBE_ADDR + g_flash_probe_layer * sizeof(PfFlashProbe));
        fp->busy = wall_clock_lo() - fp_t0;
        fp->union_blks = fp_union;
        fp->kv_wait = fp_kvw;
        fp->tiles = fp_tiles;
    }
    ++g_flash_probe_layer;
#endif
    pf_sync_chip();
}

} // namespace q38pf
