// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Hardware BF16 FPU (HiFi2 or LoFi) + 4-Chip Sharded Multicast Batched Sparse Indexer (`src/qwen38_pf_qsa_idx.h`):
// - Shards query tokens 4-ways across all 4 chips (`4x` less FPU/SFPU/selection!) + 1 `DRAM8-AG` of Top-512 lists!
// - LoFi 1-phase FPU in indexer (`2x` faster FPU!) + 32-strip slabs (`2x` fewer barriers!) + median-of-3 quickselect!
#pragma once

#include "qwen38_pf_qsa_prep.h"

namespace q38pf {

// Fast Tensix config-only setup for 3-TRISC `TT_MM_TRISC_QSA_MM` (TRISC0/1/2 handle ADC, REPLAY, MVMUL & PACR!).
static inline void pf_bf16_mm_setup_trisc_cfg(uint32_t m_rows, bool tr_b, bool full_init = true) {
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    g_brisc_tensix_dirty = true;
    const uint32_t bf16 = uint32_t(DataFormat::BF16), fp32 = uint32_t(DataFormat::FP32);
    const uint32_t x_datums = m_rows * 16u;
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(18u, 1u);
    cfg(70u, 0x00000001u);
    cfg(12u, 64u << 16);
    cfg(13u, 0u);
    cfg(64u, (16u << 16) | 0x10u | bf16);
    cfg(72u, bf16 | (tr_b ? (1u << 8) : 0u));
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    if (full_init) {
        cfg(68u, 0u);
        cfg(71u, 0u);
        cfg(2u, 0u);
        cfg(20u, 0u);
        cfg(24u, 0x0000FFFFu);
        cfg(28u, 0x00000100u);
        cfg(50u, 0x00000100u);
        cfg(56u, 0x00100000u);
        cfg(59u, 0x00000100u);
        cfg(84u, 0x00400040u);
        cfg(92u, 0u);
        cfg(112u, (x_datums << 16) | 0x10u | bf16);
        cfg(113u, 0x00000008u);
        cfg(120u, bf16);
        cfg(121u, 0x03u);
    }
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
    if (full_init) {
        if (!g_trisc_running) pf_trisc_hw_init_and_start();
        const uint32_t s_init = trisc_issue(0u, TT_MM_TRISC_MOE_INIT, 2u | (255u << 8), x_datums);
        trisc_wait(0u, s_init);
    }
}

struct PfQsaTriscSeq { uint32_t s0, s1, s2; };

static inline PfQsaTriscSeq pf_bf16_mm_trisc_launch(uint32_t a_addr, uint32_t b_addr, uint32_t out_addr,
                                                    uint32_t n_halves, uint32_t phases, uint32_t n_out,
                                                    uint32_t k_tiles, uint32_t m_rows, uint32_t a_hstride_kb,
                                                    uint32_t o_hstride_kb, uint32_t b_stride_256) {
    const uint32_t arg0 = (n_halves << 24) | (phases << 22) | (n_out << 16) | (k_tiles << 8) | m_rows;
    const uint32_t arg1 = (a_hstride_kb << 20) | (o_hstride_kb << 10) | b_stride_256;
    return {trisc_issue(0u, TT_MM_TRISC_QSA_MM, a_addr, b_addr, out_addr, arg0, arg1),
            trisc_issue(1u, TT_MM_TRISC_QSA_MM, a_addr, b_addr, out_addr, arg0, arg1),
            trisc_issue(2u, TT_MM_TRISC_QSA_MM, a_addr, b_addr, out_addr, arg0, arg1)};
}

static inline void pf_bf16_mm_trisc_wait(const PfQsaTriscSeq &q) {
    trisc_wait(0u, q.s0);
    trisc_wait(1u, q.s1);
    trisc_wait(2u, q.s2);
    FENCE();
}

// Reusable BF16-in / FP32-Dst FPU matmul: `C[m_rows][16] = A_tiled[k_tiles][m_rows][16] @ B[k_tiles][16][16]`.
// Supports `m_rows = 16, 24, 32, 48, 64` (2..8 groups of 8 rows) and `lofi` (1-phase) or `HiFi2` (2-phase)!
[[maybe_unused]] static inline void pf_bf16_mm_setup(uint32_t m_rows, bool tr_b, bool lofi = false) {
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    g_brisc_tensix_dirty = true;
    const uint32_t bf16 = uint32_t(DataFormat::BF16), fp32 = uint32_t(DataFormat::FP32);
    const uint32_t x_datums = m_rows * 16u, n_grp8 = m_rows >> 3;
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(18u, 1u);
    cfg(68u, 0u);
    cfg(70u, 0x00000001u);
    cfg(71u, 0u);
    cfg(12u, 64u << 16);
    cfg(13u, 0u);
    cfg(2u, 0u);
    cfg(20u, 0u);
    cfg(24u, 0x0000FFFFu);
    cfg(28u, 0x00000100u);
    cfg(50u, 0x00000100u);
    cfg(56u, 0x00100000u);
    cfg(59u, 0x00000100u);
    cfg(84u, 0x00400040u);
    cfg(92u, 0u);
    cfg(64u, (16u << 16) | 0x10u | bf16);
    cfg(72u, bf16 | (tr_b ? (1u << 8) : 0u));
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    cfg(112u, (x_datums << 16) | 0x10u | bf16);
    cfg(113u, 0x00000008u);
    cfg(120u, bf16);
    cfg(121u, 0x03u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 121u * 4u);
    FENCE();

    TTI_SETC16(5u, 4u);
    TTI_SETC16(15u, 0x0800u);
    TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(16u, 0x8080u);
    TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(19u, 0x8080u);
    TTI_SETC16(35u, 0x8000u);
    TTI_SETC16(37u, 0u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0820u);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 255u, 0u);
    tensix_instruction(TT_OP_SETADCXX(2u, x_datums - 1u, 0u));
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    if (!lofi) {
        tensix_instruction(TT_OP_REPLAY(0u, n_grp8, 0u, 1u));
        for (uint32_t i = 0u; i + 1u < n_grp8; ++i)
            tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
        tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, (n_grp8 - 1u) * 8u));
    }
    tensix_instruction(TT_OP_REPLAY(8u, n_grp8, 0u, 1u));
    for (uint32_t i = 0u; i + 1u < n_grp8; ++i)
        tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
    tensix_instruction(TT_OP_MVMUL(3u, 0u, 7u, (n_grp8 - 1u) * 8u));
}

[[maybe_unused, gnu::noinline]] static void pf_bf16_mm_run(uint32_t a_tiled_l1, uint32_t b_l1, uint32_t out_f32_l1,
                                                           uint32_t m_rows, uint32_t k_tiles, bool lofi = false) {
    const uint32_t n_grp8 = m_rows >> 3, n_blk4 = m_rows >> 2;
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_STALLWAIT(STALL_MATH, WAIT_PACK);
    TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
    tensix_instruction(TT_OP_SETDMAREG(0u, 16u, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, k_tiles, 0u, 1u));
    tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
    pf_set_base_pipelined(L1Base::Unpack0, b_l1);
    pf_set_base_pipelined(L1Base::Unpack1, a_tiled_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADC(2u, 0u, 1u, 0u);
    for (uint32_t k = 0u; k < k_tiles; ++k) {
        TTI_UNPACR(0u, 1u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        if (!lofi)
            tensix_instruction(TT_OP_REPLAY(0u, n_grp8, 0u, 0u));
        tensix_instruction(TT_OP_REPLAY(8u, n_grp8, 0u, 0u));
    }
    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_PACK));
    pf_set_base_pipelined(L1Base::Pack, out_f32_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETADC(4u, 0u, 1u, 0u);
    TTI_STALLWAIT(STALL_PACK, WAIT_FPU);
    for (uint32_t b = 0u; b + 1u < n_blk4; ++b)
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

// 32-lane SFPU + TTI_REPLAY `ReLU + 4-head sum` for `n_s` (<= 32) qb4 indexer strips: `dot[n_s][16][16] -> sc[n_s][4][16]`!
// Unpacks 4 strips (64 rows) per batch -> 2x fewer Unpack/Pack stalls than 2-strip qb8!
[[maybe_unused, gnu::noinline]] static void pf_idx_sfpu_relu_sum4(uint32_t dot_l1, uint32_t sc_l1, uint32_t n_s) {
    // Record 24-insn ReLU + SFPTRANSP + 4-head sum once (slots 0..23): reads Dst[rwc_d + {0,4,8,12}], leaves sum in L0!
    TTI_REPLAY(0u, 24u, 0u, 1u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    pf_vec_relu_lreg(0u);
    TTI_SFPLOAD(1u, 3u, 0u, 4u);
    pf_vec_relu_lreg(1u);
    TTI_SFPLOAD(2u, 3u, 0u, 8u);
    pf_vec_relu_lreg(2u);
    TTI_SFPLOAD(3u, 3u, 0u, 12u);
    pf_vec_relu_lreg(3u);
    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
    TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    for (uint32_t s0 = 0u; s0 < n_s; s0 += 4u) {
        const uint32_t cnt = (n_s - s0 < 4u) ? (n_s - s0) : 4u;
        const uint32_t db = ((s0 >> 2) & 1u) ? 96u : 64u;
        if (s0 > 0u) TTI_STALLWAIT(STALL_UNPACK, WAIT_SFPU);
        pf_vec_unpack_f32(dot_l1 + s0 * 1024u, cnt * 4u, 0u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint32_t dst_r = db + k * 4u;
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            for (uint32_t j = 0u; j < k; ++j) { TTI_INCRWC(0u, 8u, 0u, 0u); TTI_INCRWC(0u, 8u, 0u, 0u); }
            TTI_REPLAY(0u, 24u, 0u, 0u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dst_r));
            for (uint32_t j = 0u; j < k; ++j) { TTI_INCRWC(0u, 8u, 0u, 0u); TTI_INCRWC(0u, 8u, 0u, 0u); }
            TTI_INCRWC(0u, 2u, 0u, 0u);
            TTI_REPLAY(0u, 24u, 0u, 0u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dst_r + 2u));
        }
        pf_vec_pack(db, cnt, sc_l1 + s0 * 256u);
    }
    wait_tensix(WAIT_PACK);
    FENCE();
}

// O(sz) exact in-place Top-512 partition with full `(score, block)` median-of-3 (immune to O(N^2) on equal/zero scores!).
[[gnu::noinline, gnu::optimize("O2")]] static uint32_t pf_idx_select_top512(uint32_t *ts, uint16_t *tb, uint32_t sz,
                                                                            uint32_t &min_b_out) {
    if (sz <= TT_Q38_IDX_TOP_BLOCKS) {
        min_b_out = 0xFFFFFFFFu;
        return 0u;
    }
    auto better = [](uint32_t ua, uint16_t ba, uint32_t ub, uint16_t bb) -> bool {
        return ua > ub || (ua == ub && ba < bb);
    };
    uint32_t lo = 0u, hi = sz;
    constexpr uint32_t kTarget = TT_Q38_IDX_TOP_BLOCKS;
    while (lo + 1u < hi) {
        const uint32_t last = hi - 1u, mid = lo + ((hi - lo) >> 1);
        const bool ab = better(ts[lo], tb[lo], ts[mid], tb[mid]);
        const bool ac = better(ts[lo], tb[lo], ts[last], tb[last]);
        const bool bc = better(ts[mid], tb[mid], ts[last], tb[last]);
        const uint32_t piv_i = (ab ^ ac) ? lo : ((!ab ^ bc) ? mid : last);
        const uint32_t pu = ts[piv_i];
        const uint16_t pb = tb[piv_i];
        ts[piv_i] = ts[last]; ts[last] = pu;
        tb[piv_i] = tb[last]; tb[last] = pb;
        uint32_t st = lo;
        for (uint32_t i = lo; i < last; ++i) {
            const uint32_t ui = ts[i];
            if (ui > pu || (ui == pu && tb[i] < pb)) {
                ts[i] = ts[st]; ts[st] = ui;
                const uint16_t tbi = tb[st]; tb[st] = tb[i]; tb[i] = tbi;
                ++st;
            }
        }
        ts[last] = ts[st]; ts[st] = pu;
        tb[last] = tb[st]; tb[st] = pb;
        if (st == kTarget) break;
        if (st < kTarget) lo = st + 1u; else hi = st;
    }
    uint32_t min_u = ts[0];
    uint32_t max_b = tb[0];
    for (uint32_t i = 1u; i < kTarget; ++i) {
        if (ts[i] < min_u || (ts[i] == min_u && tb[i] > max_b)) {
            min_u = ts[i];
            max_b = tb[i];
        }
    }
    min_b_out = max_b;
    return min_u;
}

// BRISC lane r=0 filter at full -O2 (runs concurrently with TRISC0 r=1, TRISC1 r=2, TRISC2 r=3 -> 4x faster idx!).
[[gnu::noinline, gnu::optimize("O2")]] static void pf_qsa_filter_lane0(uint32_t sc_l1, uint32_t st_l1, uint32_t hs_l1,
                                                                       uint32_t n_my, uint32_t, uint32_t fs0,
                                                                       uint32_t fcnt) {
    auto *hs = (uint32_t *)hs_l1;
    auto *hb = (uint16_t *)(hs_l1 + 0x030000u);
    auto *st_arr = (uint32_t *)st_l1;
    for (uint32_t gi = 0u; gi < n_my; ++gi) {
        const uint32_t ti = gi * 4u;
        uint32_t *st = st_arr + ti * 4u;
        const uint32_t ql = st[0];
        if (ql <= TT_Q38_IDX_TOP_BLOCKS) continue;
        uint32_t *ts = hs + ti * 1024u;
        uint16_t *tb = hb + ti * 1024u;
        uint32_t sz = st[1], min_u = st[2], min_b = st[3];
        for (uint32_t si = 0u; si < fcnt; ++si) {
            const uint32_t s = fs0 + si, b0 = ((s >> 3) << 7) + (s & 7u);
            if (b0 >= ql) continue;
            const auto *sc_row = (const uint32_t *)(sc_l1 + (si * n_my + gi) * 256u);
            uint32_t min_eff = min_u + ((b0 >= min_b && min_u < 0x7F800000u) ? 1u : 0u);
            if (min_b != 0xFFFFFFFFu && min_eff > 0u && b0 + 120u < ql) {
                for (uint32_t row = 0u; row < 16u; row += 4u) {
                    const uint32_t v0 = sc_row[row], v1 = sc_row[row + 1u];
                    const uint32_t v2 = sc_row[row + 2u], v3 = sc_row[row + 3u];
                    if (__builtin_expect((v0 >= min_eff) | (v1 >= min_eff) | (v2 >= min_eff) | (v3 >= min_eff), 0)) {
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const uint32_t v = sc_row[row + k];
                            if (v >= min_eff && v < 0x7F800000u) {
                                ts[sz] = v; tb[sz] = uint16_t(b0 + ((row + k) << 3));
                                if (++sz == 1024u) {
                                    min_u = pf_idx_select_top512(ts, tb, sz, min_b);
                                    min_eff = min_u + ((b0 >= min_b && min_u < 0x7F800000u) ? 1u : 0u);
                                    sz = TT_Q38_IDX_TOP_BLOCKS;
                                }
                            }
                        }
                    }
                }
            } else {
                const uint32_t r_lim = (b0 + 120u < ql) ? 16u : (((ql - 1u - b0) >> 3) + 1u);
                for (uint32_t row = 0u; row < r_lim; ++row) {
                    const uint32_t m = sc_row[row] & 0x7FFFFFFFu;
                    const uint32_t u = (m >= 0x7F800000u) ? 0u : m;
                    const uint32_t b = b0 + (row << 3);
                    if (min_b != 0xFFFFFFFFu && (u < min_u || (u == min_u && b >= min_b))) continue;
                    ts[sz] = u; tb[sz] = uint16_t(b);
                    if (++sz == 1024u) {
                        min_u = pf_idx_select_top512(ts, tb, sz, min_b);
                        sz = TT_Q38_IDX_TOP_BLOCKS;
                    }
                }
            }
        }
        st[1] = sz; st[2] = min_u; st[3] = min_b;
    }
}

// Phase 2a: 4-Chip Sharded Multicast LoFi FPU + Overlapped 3-TRISC/BRISC Filter Sparse Indexer (`qb4`, batched!).
[[gnu::noinline]] static void pf_qsa_sparse_indexer(const PfLayerDesc &ld, const PfScratchDesc &sc, uint32_t pos0,
                                                    uint32_t seq_len, uint32_t valid_len) {
    const uint32_t max_blk = g_pack.active ? ((pos0 + g_pack.seg_len - 1u) >> 2)
                                           : ((valid_len > 0u) ? ((pos0 + valid_len - 1u) >> 2) : 0u);
    if (max_blk <= TT_Q38_IDX_TOP_BLOCKS)
        return;
    const uint32_t w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t n_qb4_tot = seq_len >> 2;
    const bool shard_idx = (g_cfg.num_chips == 4u) && ((seq_len & 255u) == 0u);
    const uint32_t n_loc_qb4 = shard_idx ? (n_qb4_tot >> 2) : n_qb4_tot;
    const uint32_t c_per_seg = g_pack.active ? (g_cfg.num_chips / g_pack.n_segs) : g_cfg.num_chips;
    const uint32_t seg_u = g_pack.active ? (g_cfg.chip_idx / c_per_seg) : 0u;
    const uint32_t ik_base = ld.idx_k_addr + (g_pack.active ? g_pack.uslot[seg_u] * ld.aux_slot_stride : 0u);
    const uint32_t slab_s = shard_idx ? 32u : 16u;
    const uint32_t max_batch = 3u; // Stacks ALL `n_my <= 3` qb4s into ONE `m_rows = 16/32/48` `idx_k` unpack (3x faster!)
    const uint32_t n_grps = (((max_blk + 7u) >> 3) + 15u) >> 4;
    const uint32_t n_strips = n_grps * 8u;

    constexpr uint32_t kMaxMyG = 3u, kCap = 1024u;
    const uint32_t iq_all_l1 = TT_PF_L1_ARENA_ADDR;              // 12 KB: <= 3 x 4 KB raw qb4
    const uint32_t iq_pack_l1 = TT_PF_L1_ARENA_ADDR + 0x003000u; // 12 KB: stacked [8 kt][n_my*16][16 BF16]!
    const uint32_t hs_all_l1 = TT_PF_L1_ARENA_ADDR + 0x00C000u;  // 48 KB (12 tok x 4 KB; hb at +0x30000!)
    const uint32_t hb_all_l1 = TT_PF_L1_ARENA_ADDR + 0x03C000u;  // 24 KB (keep exact +0x30000 stride for run_qsa_filt_trisc!)
    const uint32_t ik_m0 = TT_PF_L1_ARENA_ADDR + 0x054000u;      // 128 KB: slab 0 (<= 32 strips)
    const uint32_t ik_m1 = TT_PF_L1_ARENA_ADDR + 0x074000u;      // 128 KB: slab 1 (<= 32 strips)
    const uint32_t sc_l1 = TT_PF_L1_ARENA_ADDR + 0x094000u;      // 24 KB scores (32 strips x 3 qb4 x 256 B!)
    const uint32_t sel_out_l1 = TT_PF_L1_ARENA_ADDR + 0x0A0000u; // 4 KB Top-512 writeback
    const uint32_t st_l1 = TT_PF_L1_ARENA_ADDR + 0x0A1000u;      // 192 B: 12 x {q_lim, bsz, min_u, min_b} for 4-CPU filter!

    auto root_issue_all = [&](uint32_t s_base, uint32_t cnt, uint32_t dst_l1) {
        if (!g_cfg.is_root || cnt == 0u) return;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t s = s_base + i;
            noc_read_async(g_cfg.dram_noc0[s & 7u], ik_base + (s >> 3) * 4096u, dst_l1 + i * 4096u, 4096u,
                           i >> 3, i & 3u);
        }
    };
    auto root_wait_all = [&](uint32_t cnt) {
        if (!g_cfg.is_root || cnt == 0u) return;
        const uint32_t n_id = (cnt + 7u) >> 3;
        for (uint32_t id = 0u; id < n_id; ++id) noc_wait_id(NOC0_BASE, id);
    };
    auto *hs = (uint32_t *)hs_all_l1;
    auto *hb = (uint16_t *)hb_all_l1;
    auto *st_arr = (uint32_t *)st_l1;

    for (uint32_t pass_lo = 0u; pass_lo < n_loc_qb4; pass_lo += nw * max_batch) {
    const uint32_t pass_hi = (n_loc_qb4 - pass_lo < nw * max_batch) ? n_loc_qb4 : (pass_lo + nw * max_batch);
    uint32_t my_qb4[kMaxMyG]{};
    uint32_t my_max_s = 0u, n_my = 0u;
    for (uint32_t lqb4 = pass_lo + w; lqb4 < pass_hi && n_my < max_batch; lqb4 += nw) {
        const uint32_t qb4 = shard_idx
                                 ? (g_pack.active ? (g_cfg.chip_idx * n_loc_qb4 + lqb4)
                                                  : (((((lqb4 >> 4) << 2) | g_cfg.chip_idx) << 4) | (lqb4 & 15u)))
                                 : lqb4;
        const uint32_t t0 = qb4 << 2;
        if (t0 >= valid_len) continue;
        const uint32_t lt0 = g_pack.active ? (t0 - seg_u * g_pack.seg_len) : t0;
        const uint32_t ql_hi = g_pack.active ? ((pos0 + lt0 + 3u) >> 2)
                                             : ((pos0 + ((t0 + 3u < valid_len) ? (t0 + 3u) : (valid_len - 1u))) >> 2);
        if (ql_hi <= TT_Q38_IDX_TOP_BLOCKS) continue;
        const uint32_t qb8 = qb4 >> 1, sub4 = qb4 & 1u;
        noc_read_async(g_cfg.dram_noc0[qb8 & 7u], sc.aux_work_addr + kQsaIqNormOff + (qb8 >> 3) * 8192u + sub4 * 4096u,
                       iq_all_l1 + n_my * 4096u, 4096u, ID_AUX0, w & 3u);
        for (uint32_t r = 0u; r < 4u; ++r) {
            uint32_t *st = st_arr + (n_my * 4u + r) * 4u;
            st[0] = (t0 + r < valid_len) ? ((pos0 + lt0 + r) >> 2) : 0u;
            st[1] = 0u;
            st[2] = 0u;
            st[3] = 0xFFFFFFFFu;
        }
        const uint32_t ms = ((((ql_hi + 7u) >> 3) + 15u) >> 4) * 8u;
        if (ms > my_max_s) my_max_s = ms;
        my_qb4[n_my++] = qb4;
    }
    if (n_my > 0u) noc_wait_id(NOC0_BASE, ID_AUX0);
    // Stack all `n_my <= 3` qb4s ONCE into contiguous `[8 kt][n_my*16][16 BF16]` (`iq_use`) -> 3x fewer `idx_k` unpacks!
    const uint32_t iq_use = (n_my > 1u) ? iq_pack_l1 : iq_all_l1;
    if (n_my > 1u) {
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
            for (uint32_t g = 0u; g < n_my; ++g) {
                const auto *sp = (const uint32_t *)(iq_all_l1 + g * 4096u + kt * 512u);
                auto *dp = (uint32_t *)(iq_pack_l1 + (kt * n_my + g) * 512u);
                for (uint32_t u = 0u; u < 128u; ++u) dp[u] = sp[u];
            }
        }
    }
    FENCE_L1();

    // Reverse slab scan (most recent blocks FIRST -> immediate high RoPE min_u threshold, ~5-10x fewer quickselects!)
    const uint32_t n_slabs = (n_strips + slab_s - 1u) / slab_s;
    const uint32_t init_s0 = (n_slabs > 0u) ? ((n_slabs - 1u) * slab_s) : 0u;
    const uint32_t init_cnt = (n_strips > init_s0) ? (n_strips - init_s0) : 0u;
    root_issue_all(init_s0, init_cnt, ik_m0);
    root_wait_all(init_cnt);
    if (g_cfg.is_root && init_cnt > 0u) mcast_all(ik_m0, ik_m0, init_cnt * 4096u);
    if (n_my > 0u) pf_bf16_mm_setup_trisc_cfg(n_my * 16u, false); // ONCE per pass (m_rows = 16/32/48)!
    pf_sync_chip();

    bool idx_rec = true;
    for (uint32_t si_rev = 0u; si_rev < n_slabs; ++si_rev) {
        const uint32_t s0 = (n_slabs - 1u - si_rev) * slab_s;
        const uint32_t sl_idx = si_rev & 1u;
        const uint32_t cur_ik = sl_idx ? ik_m1 : ik_m0, nxt_ik = sl_idx ? ik_m0 : ik_m1;
        const uint32_t cnt = (n_strips - s0 < slab_s) ? (n_strips - s0) : slab_s;
        const bool has_nxt = (si_rev + 1u < n_slabs);
        const uint32_t nxt_s0 = has_nxt ? (s0 - slab_s) : 0u;
        const uint32_t nxt_cnt = has_nxt ? slab_s : 0u;

        // Overlap ALL <= 32 strips (4 NoC0 IDs!) behind 3x-fused `Q@K^T + ReLU + sum4`,
        // then overlap the ENTIRE 128 KB `mcast_all_async` behind 4-CPU parallel `QSA_FILT`!
        if (has_nxt) root_issue_all(nxt_s0, nxt_cnt, nxt_ik);

        const bool do_cur = (n_my > 0u && s0 < my_max_s);
        if (do_cur) {
            const uint32_t arg0 = (1u << 24) | (1u << 22) | (cnt << 16) | (8u << 8) | (n_my * 16u);
            const uint32_t arg1 = 16u;
            const PfQsaTriscSeq q_idx = {
                trisc_issue(0u, TT_MM_TRISC_QSA_IDX, iq_use, cur_ik, sc_l1, arg0, arg1),
                trisc_issue(1u, TT_MM_TRISC_QSA_IDX, iq_use, cur_ik, idx_rec ? 1u : 0u, arg0, arg1),
                trisc_issue(2u, TT_MM_TRISC_QSA_IDX, iq_use, cur_ik, sc_l1, arg0, arg1),
            };
            idx_rec = false;
            pf_bf16_mm_trisc_wait(q_idx);
        }
        if (has_nxt && g_cfg.is_root) {
            root_wait_all(nxt_cnt);
            mcast_all_async(nxt_ik, nxt_ik, nxt_cnt * 4096u);
        }
        if (do_cur) {
            const uint32_t f_base = (n_my << 16) | (slab_s << 8) | cnt;
            const uint32_t f0 = trisc_issue(0u, TT_MM_TRISC_QSA_FILT, sc_l1, st_l1, hs_all_l1, (1u << 24) | f_base, s0);
            const uint32_t f1 = trisc_issue(1u, TT_MM_TRISC_QSA_FILT, sc_l1, st_l1, hs_all_l1, (2u << 24) | f_base, s0);
            const uint32_t f2 = trisc_issue(2u, TT_MM_TRISC_QSA_FILT, sc_l1, st_l1, hs_all_l1, (3u << 24) | f_base, s0);
            pf_qsa_filter_lane0(sc_l1, st_l1, hs_all_l1, n_my, slab_s, s0, cnt);
            trisc_wait(0u, f0);
            trisc_wait(1u, f1);
            trisc_wait(2u, f2);
            FENCE();
        }
        if (has_nxt) {
            if (g_cfg.is_root) noc_wait_wr_sent(NOC0_BASE, ID_CAST);
            pf_sync_chip();
        }
    }

    // 4-CPU parallel final Top-512 partition across `r = 0,1,2,3`!
    if (n_my > 0u) {
        const uint32_t f_base = (n_my << 16) | (slab_s << 8);
        const uint32_t f0 = trisc_issue(0u, TT_MM_TRISC_QSA_FILT, sc_l1, st_l1, hs_all_l1, (1u << 24) | f_base, 0u);
        const uint32_t f1 = trisc_issue(1u, TT_MM_TRISC_QSA_FILT, sc_l1, st_l1, hs_all_l1, (2u << 24) | f_base, 0u);
        const uint32_t f2 = trisc_issue(2u, TT_MM_TRISC_QSA_FILT, sc_l1, st_l1, hs_all_l1, (3u << 24) | f_base, 0u);
        for (uint32_t gi = 0u; gi < n_my; ++gi) {
            const uint32_t ti = gi * 4u;
            uint32_t *st = st_arr + ti * 4u;
            if (st[0] > TT_Q38_IDX_TOP_BLOCKS && st[1] > TT_Q38_IDX_TOP_BLOCKS) {
                uint32_t dummy_b = 0u;
                pf_idx_select_top512(hs + ti * kCap, hb + ti * kCap, st[1], dummy_b);
            }
        }
        trisc_wait(0u, f0);
        trisc_wait(1u, f1);
        trisc_wait(2u, f2);
        FENCE();
    }

    for (uint32_t gi = 0u; gi < n_my; ++gi) {
        const uint32_t t0 = my_qb4[gi] << 2;
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t ti = gi * 4u + r;
            if (st_arr[ti * 4u] <= TT_Q38_IDX_TOP_BLOCKS) continue;
            const auto *sp = (const uint32_t *)(hb + ti * kCap);
            auto *dp = (uint32_t *)(sel_out_l1 + r * 1024u);
            for (uint32_t u = 0u; u < 256u; ++u) dp[u] = sp[u];
            FENCE_L1();
            const uint32_t t = t0 + r;
            noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[t & 7u], pf_qsa_sel_dram_addr(sc.aux_work_addr, seq_len, t),
                               sel_out_l1 + r * 1024u, 1024u, ID_OUT_WR, true, (w + r) & 3u);
        }
        noc_wait_id(NOC1_BASE, ID_OUT_WR);
    }
    pf_sync_chip();
    }
    if (shard_idx) {
        const uint32_t sel_ch_sh = ((seq_len >> 2) >> 3) * 1024u;
        pf_eth_dram8_sync(sc.aux_work_addr + kQsaSelOff + g_cfg.chip_idx * sel_ch_sh, sc.aux_work_addr + kQsaSelOff,
                          sel_ch_sh, false);
    }
}

} // namespace q38pf
