// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// QSA Prefill Phase 1 (`src/qwen38_pf_qsa_prep.h`):
// - Zero-centered RMSNorm + partial 64-dim RoPE on `Q[6][256]`, `K[256]`, `Idx_Q[4][128]`
// - Direct parallel hardware-`PACR` BFP8 4-tok KV cache packing into Track 1/2 `ld.state_addr` (`2176 B/blk`, ch=blk&7)
// - Direct parallel 16-block `pack_bf16_tensix_rows` `idx_k` packing into Track 1/2 `ld.idx_k_addr` (`4096 B/grp`)
// - Exact `QsaTail` (`10240 B` on ch 0) read/write at `ld.aux_state_addr` for arbitrary `pos0` & `valid_len`!
#pragma once

#include "qwen38_pf_vec.h"

namespace q38pf {

constexpr uint32_t kQsaQNormOff = 0x000000u;  // 6 heads x (n_qb/8) x 8192 B (ch = qb & 7, [16 d][16 q][16 BF16])
constexpr uint32_t kQsaIqNormOff = 0x1A0000u; // (n_qb8/8) x 8192 B (ch = qb8 & 7, [8 d][32 rows = 8t x 4h][16 BF16])
constexpr uint32_t kQsaKvRawOff = 0x240000u;  // T x 2560 B (K_f32 1024B + V_f32 1024B + IdxK_raw_f32 512B, ch = t & 7)
constexpr uint32_t kQsaSelOff = 0x3A0000u;    // T x 1024 B (uint16_t[512] Top-512 selected block IDs, ch = t & 7)

// 4-chip gm&3 interleaved Top-512 address (gives all 4 chips equal 25% of pos >= 2048 sparse work -> 2x faster 4K idx!).
static inline uint32_t pf_qsa_sel_dram_addr(uint32_t aux_base, uint32_t seq_len, uint32_t t) {
    if (g_cfg.num_chips == 4u && ((seq_len & 255u) == 0u)) {
        if (g_pack.active) return aux_base + kQsaSelOff + (t >> 3) * 1024u;
        const uint32_t c = (t >> 6) & 3u;
        const uint32_t loc_t = ((t >> 8) << 6) | (t & 63u);
        const uint32_t sel_ch_sh = ((seq_len >> 2) >> 3) * 1024u;
        return aux_base + kQsaSelOff + c * sel_ch_sh + (loc_t >> 3) * 1024u;
    }
    return aux_base + kQsaSelOff + (t >> 3) * 1024u;
}

struct PfQsaTail {
    float k[4][TT_Q38_QSA_HEAD_DIM];     // 4096 B
    float v[4][TT_Q38_QSA_HEAD_DIM];     // 4096 B
    float idx_k[4][TT_Q38_IDX_HEAD_DIM]; // 2048 B
};
static_assert(sizeof(PfQsaTail) == 10240u);

// Zero-centered RMSNorm `(1+w)` + 64-dim partial rotate-half RoPE (matches Track 1/2 `bm_qsa_norm_rope_scalar`!).
static inline void pf_qsa_norm_rope_f32(float *vec, const uint16_t *nw, uint32_t dim, const float *rope_cs) {
    float sq = 0.0f;
    for (uint32_t d = 0u; d < dim; ++d)
        sq += vec[d] * vec[d];
    const float inv_dim = (dim == 256u) ? (1.0f / 256.0f) : (1.0f / 128.0f);
    const float ir = q38_rsqrtf(sq * inv_dim + 1e-6f);
    for (uint32_t d = 0u; d < dim; ++d) {
        vec[d] = q38_bf16_to_f32(q38_f32_to_bf16(vec[d] * ir * (1.0f + q38_bf16_to_f32(nw[d]))));
    }
    constexpr uint32_t kHalf = TT_Q38_QSA_ROPE_DIM / 2u;
    for (uint32_t i = 0u; i < kHalf; ++i) {
        const float c = rope_cs[i], s = rope_cs[kHalf + i];
        const float x0 = vec[i], x1 = vec[i + kHalf];
        vec[i] = x0 * c - x1 * s;
        vec[i + kHalf] = x1 * c + x0 * s;
    }
}

// Hoisted setup for hardware Tensix PACR BFP8 pack of 4 tokens x 256 dims (1024 FP32 -> 1088 B = [64 exp][1024 mant]).
static inline void pf_pack_kv4_bfp8_setup() {
    pf_vec_setup(false);
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
    cfg(70u, 0x00000061u); // Dst32b FP32 -> Pack BFP8
    cfg(68u, 4u << 16);    // 64 B exponent section
    (void)PHYS_RD32(TENSIX_CFG_BASE + 68u * 4u);
    FENCE();
}

static inline void pf_pack_kv4_bfp8_half_fast(uint32_t tok4_f32_l1, uint32_t out_1088_l1, uint32_t dst_row = 0u) {
    pf_vec_unpack_f32(tok4_f32_l1, 16u, dst_row, (dst_row == 0u) ? WAIT_PACK : 0u);
    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_PACK));
    pf_set_base_pipelined(L1Base::Pack, out_1088_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
    TTI_STALLWAIT(STALL_PACK, WAIT_UNPACK0);
    for (uint32_t i = 0u; i < 15u; ++i)
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

// Fused BFP8-KV Unpack + Hardware Transpose DIRECTLY into `kt_l1[kc][16 d][16][16]` / `vt_l1[16 d][kc][16][16]`!
// Eliminates `k_bf_l1`/`v_bf_l1` (128 KB L1) AND 100% of `pf_hw_tr_block8` (`unp+tr: 1.91 -> ~0.30 ms` = 6x faster!).
static inline void pf_qsa_fused_kv_tr_setup(bool record_replay = true) {
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    g_brisc_tensix_dirty = true;
    const uint32_t bfp8 = uint32_t(DataFormat::BFP8), bf16 = uint32_t(DataFormat::BF16);
    cfg(1u, (bfp8 << 17) | (bf16 << 21) | (bf16 << 25)); // Dst16b (1024 rows BF16!)
    cfg(18u, 0u);
    cfg(70u, 0x00000551u); // Dst16b BF16 -> Pack BF16
    cfg(12u, 32u << 16);
    cfg(13u, 32u * 32u);   // Zstride = 32 rows -> AddrMod1 ZsrcIncr=1 advances +4 tokens!
    cfg(15u, 4096u);       // Zdst_stride = 4096 B -> AddrMod3 ZdstIncr=1 streams all 8 V tiles with ZERO WAIT_PACK!
    cfg(64u, (16u << 16) | 0x10u | bfp8);
    cfg(65u, (4u << 16) | 16u);
    cfg(72u, bfp8);
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    if (record_replay) {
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
    }
    TTI_SETC16(5u, 4u);
    TTI_SETC16(37u, 0x2001u); // Packer AddrMod0 (K): ZsrcClear | YsrcIncr=1 (contiguous 4KB stream, ZERO WAIT_PACK!)
    TTI_SETC16(38u, 0x1000u); // Packer AddrMod1: ZsrcIncr = 1 (+32 Dst16b rows = +4 tokens!)
    TTI_SETC16(39u, 0xA820u); // Packer AddrMod2: ZdstClear | ZsrcClear | YdstClear | YsrcClear
    TTI_SETC16(40u, 0x6001u); // Packer AddrMod3 (V): ZdstIncr=1 (+4096 B) | ZsrcClear | YsrcIncr=1!
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
    TTI_DMANOP;
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_SETADCXX(1u, 1023u, 0u));
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    // Record 2x8 = 16 MOVA2D macros (`0..7` for K -> Dst16b[0..255], `8..15` for V -> Dst16b[256..511]) using RWC_Dst!
    // BRISC REPLAY is private (never clobbered by TRISC1 QSA_MM/SM/ACC), so skip re-recording on slabs i0 > 0!
    if (record_replay) {
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_REPLAY(0u, 8u, 0u, 1u));
        for (uint32_t t = 0u; t < 4u; ++t) {
            PHYS_WR32(TENSIX_INST_BASE, TT_OP_MOVA2D(0u, t * 16u + 0u, 0u, 2u, t * 8u));
            PHYS_WR32(TENSIX_INST_BASE, TT_OP_MOVA2D(0u, t * 16u + 8u, 0u, 2u, 128u + t * 8u));
        }
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_REPLAY(8u, 8u, 0u, 1u));
        for (uint32_t t = 0u; t < 4u; ++t) {
            PHYS_WR32(TENSIX_INST_BASE, TT_OP_MOVA2D(0u, t * 16u + 0u, 0u, 2u, 256u + t * 8u));
            PHYS_WR32(TENSIX_INST_BASE, TT_OP_MOVA2D(0u, t * 16u + 8u, 0u, 2u, 384u + t * 8u));
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void pf_qsa_fused_kv_tr_kc(uint32_t kv_blk_base, uint32_t half_off, uint32_t nb_k,
                                                    uint32_t dst_base, uint32_t dst_d_stride,
                                                    uint32_t slot = 0u, bool wait_pack_before = true) {
    const uint32_t d_off = slot ? 256u : 0u;
    const uint32_t rep_st = slot ? 8u : 0u;
    if (wait_pack_before) TTI_STALLWAIT(STALL_MATH, WAIT_PACK);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    if (nb_k < 4u) {
        if (!wait_pack_before && slot == 0u) TTI_STALLWAIT(STALL_MATH, WAIT_PACK);
        for (uint32_t g = 0u; g < 16u; ++g)
            tensix_instruction(TT_OP_ZEROACC(1u, 0u, 0u, 0u, (slot ? 16u : 0u) + g)); // Dst16b: use_32b=0 clears exact 16-row faces [0..255] / [256..511]!
    }
    for (uint32_t b4 = 0u; b4 < nb_k; ++b4) {
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        pf_set_base_pipelined(L1Base::Unpack0, kv_blk_base + b4 * TT_Q38_KV_BFP8_BLK_BYTES + half_off);
        TTI_NOP; TTI_NOP; TTI_NOP;
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADC(1u, 1u, 1u, 0u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        tensix_instruction(TT_OP_REPLAY(rep_st, 8u, 0u, 0u));
        TTI_CLEARDVALID(1u, 0u);
        if (b4 + 1u < nb_k) {
            TTI_INCRWC(0u, 8u, 0u, 0u); TTI_INCRWC(0u, 8u, 0u, 0u);
            TTI_INCRWC(0u, 8u, 0u, 0u); TTI_INCRWC(0u, 8u, 0u, 0u);
        }
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    // 2-burst streaming PACR (`d=0..7` and `d=8..15`): cuts 16 full packer drains down to 2 (ZERO WAIT_PACK between d)!
    const bool is_v = (dst_d_stride == 4096u);
    for (uint32_t h = 0u; h < 2u; ++h) {
        if (h == 0u) TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON | STALL_PACK, WAIT_FPU | WAIT_PACK);
        else TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_PACK);
        pf_set_base_pipelined(L1Base::Pack, dst_base + h * 8u * dst_d_stride);
        TTI_NOP; TTI_NOP; TTI_NOP;
        TTI_SETADCZW(4u, 0u, 0u, 0u, 0u, 15u);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, d_off + (h ? 128u : 0u)));
        if (is_v) {
            for (uint32_t d = 0u; d < 7u; ++d) {
                TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
                TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
                TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
                TTI_PACR(0u, 0u, 1u, 3u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
            }
        } else {
            for (uint32_t d = 0u; d < 7u; ++d) {
                TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
                TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
                TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
                TTI_PACR(0u, 0u, 1u, 0u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
            }
        }
        TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
        TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
        TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
        TTI_PACR(0u, 0u, 1u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    }
}

// Hardware Tensix UNPACR BFP8 unpack of 1088 B (4 tokens x 256 dims) -> BF16 `[4][256]` (2048 B) in L1!
[[maybe_unused]] static inline void pf_qsa_bfp8_kv_setup() {
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    g_brisc_tensix_dirty = true;
    const uint32_t bfp8 = uint32_t(DataFormat::BFP8);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    cfg(1u, (bfp8 << 17) | (bf16 << 21) | (bf16 << 25) | (1u << 29));
    cfg(18u, 1u);
    cfg(68u, 0u);
    cfg(70u, 0x00000551u); // Dst32b FP32 -> Pack BF16
    cfg(71u, 0u);
    cfg(12u, 32u << 16);
    cfg(13u, 0u);
    cfg(24u, 0x0000FFFFu);
    cfg(50u, 0x00000100u);
    cfg(64u, (16u << 16) | 0x10u | bfp8);
    cfg(65u, (4u << 16) | 16u);
    cfg(72u, bfp8);
    cfg(73u, 0x03u);
    cfg(84u, 0x00400040u);
    cfg(86u, (16u << 16) | 16u);
    cfg(92u, 0u);
    TTI_SETC16(5u, 4u);
    TTI_SETC16(37u, 0u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0820u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
    TTI_DMANOP;
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_SETADCXX(1u, 1023u, 0u));
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    // Record ping-pong Dst[0..63] (slot 0..8) & Dst[64..127] (slot 9..17) MOVA2D + 16-PACR (slot 18..31? 16 PACRs = 2x8)!
    TTI_REPLAY(0u, 9u, 0u, 1u);
    for (uint32_t i = 0u; i < 64u; i += 8u)
        tensix_instruction(TT_OP_MOVA2D(0u, i, 0u, 2u, i));
    TTI_CLEARDVALID(1u, 0u);
    TTI_REPLAY(9u, 9u, 0u, 1u);
    for (uint32_t i = 0u; i < 64u; i += 8u)
        tensix_instruction(TT_OP_MOVA2D(0u, i, 0u, 2u, 64u + i));
    TTI_CLEARDVALID(1u, 0u);
    TTI_REPLAY(18u, 8u, 0u, 1u);
    for (uint32_t i = 0u; i < 8u; ++i)
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
}

[[maybe_unused]] static inline void pf_qsa_unpack_bfp8_to_bf16(uint32_t bfp8_1088_l1, uint32_t out_2048_l1,
                                                              uint32_t dst_slot = 0u) {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
    pf_set_base_pipelined(L1Base::Unpack0, bfp8_1088_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADC(1u, 1u, 1u, 0u);
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_STALLWAIT(STALL_MATH, WAIT_PACK);
    tensix_instruction(TT_OP_REPLAY((dst_slot & 1u) ? 9u : 0u, 9u, 0u, 0u));
    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_PACK));
    pf_set_base_pipelined(L1Base::Pack, out_2048_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, (dst_slot & 1u) ? 64u : 0u));
    TTI_STALLWAIT(STALL_PACK, WAIT_FPU);
    TTI_REPLAY(18u, 8u, 0u, 0u);
    TTI_REPLAY(18u, 7u, 0u, 0u);
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

// Phase 1: Normalize + RoPE `Q[6]`, `Idx_Q[4]`, `K`, `V`, `Idx_K` -> write `ld.state_addr`, `ld.idx_k_addr`, `QsaTail`!
[[gnu::noinline]] static void pf_qsa_prep_kv_q(const PfLayerDesc &ld, const PfGlobalDesc &gd, const PfScratchDesc &sc,
                                               uint32_t pos0, uint32_t seq_len, uint32_t valid_len, bool reset_state,
                                               uint32_t tail_ch = 0u, bool kv_only = false) {
    const uint32_t w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t n_qb = seq_len >> 4;  // 16-tok Q blocks
    const uint32_t n_qb8 = seq_len >> 3; // 8-tok Idx_Q blocks
    const uint32_t qb_per_ch = (n_qb + 7u) >> 3;

    const uint32_t p0_l1 = TT_PF_L1_ARENA_ADDR;              // 1536 B: qn(512)+kn(512)+iqn(256)+ikn(256)
    const uint32_t tail_l1 = TT_PF_L1_ARENA_ADDR + 0x00800u; // 10,240 B: prior/final QsaTail
    const uint32_t rp_l1 = TT_PF_L1_ARENA_ADDR + 0x03400u;   // 16 x 256 B = 4 KB RoPE table slice
    const uint32_t raw_l1 = TT_PF_L1_ARENA_ADDR + 0x05000u;  // 32 KB: raw faces staging
    const uint32_t out_l1 = TT_PF_L1_ARENA_ADDR + 0x0E000u;  // 32 KB: packed output staging

    if (g_cfg.is_root) {
        noc_read_sync(g_cfg.dram_noc0[0], ld.param0_addr, p0_l1, 1536u);
        mcast_all(p0_l1, p0_l1, 1536u);
        if (!reset_state && (pos0 & 3u) != 0u) {
            noc_read_sync(g_cfg.dram_noc0[tail_ch & 7u], ld.aux_state_addr, tail_l1, sizeof(PfQsaTail));
            mcast_all(tail_l1, tail_l1, sizeof(PfQsaTail));
        }
    }
    pf_sync_chip();

    const auto *qn_w = (const uint16_t *)(p0_l1 + 0u);
    const auto *kn_w = (const uint16_t *)(p0_l1 + 512u);
    const auto *iqn_w = (const uint16_t *)(p0_l1 + 1024u);
    const auto *ikn_w = (const uint16_t *)(p0_l1 + 1280u);

    // 1a. 32-lane SFPU `Q[2 hf][n_qb]` zero-centered RMSNorm + 64-dim RoPE -> direct stacked `[16 d][3 ql][16 q]` (`24 KB`)!
    // Reuses RoPE `rp_l1`/`cs_l1` across all 3 heads of `hf` (3x less RoPE work!) and deletes 48 KB scalar Q copy in Flash!
    const uint32_t qw_l1 = TT_PF_L1_ARENA_ADDR + 0x18000u; // 4 KB: 16 faces x 4 rows x 16 F32 (1+qn_w)
    const uint32_t ir_l1 = TT_PF_L1_ARENA_ADDR + 0x19000u; // 1 KB: 16 rows x 16 F32 inv_rms
    const uint32_t cs_l1 = TT_PF_L1_ARENA_ADDR + 0x1A000u; // 4 KB: 4 faces x 16 rows x 16 F32 (c0,c1,s0,s1)
    const uint32_t q_out_l1 = TT_PF_L1_ARENA_ADDR + 0x20000u; // 2 x 24 KB double-buffered stacked Q!
    const uint32_t q_raw_l1 = TT_PF_L1_ARENA_ADDR + 0x2C000u; // 2 x 8 KB double-buffered raw Q head!
    if (!kv_only) {
    {
        auto *qwf = (float *)qw_l1;
        for (uint32_t f = 0u; f < 16u; ++f) {
            for (uint32_t l = 0u; l < 16u; ++l) {
                const float v = 1.0f + q38_bf16_to_f32(qn_w[f * 16u + l]);
                qwf[(f * 4u + 0u) * 16u + l] = v;
                qwf[(f * 4u + 1u) * 16u + l] = v;
                qwf[(f * 4u + 2u) * 16u + l] = v;
                qwf[(f * 4u + 3u) * 16u + l] = v;
            }
        }
        FENCE_L1();
    }
    pf_vec_setup(false);
    pf_vec_unpack_f32(qw_l1, 16u, 320u); // Dst[320..383] = 1+qn_w (persists across ALL Q-blocks!)
    wait_tensix(WAIT_UNPACK0);

    uint32_t q_it = 0u;
    for (uint32_t task = w; task < 2u * n_qb; task += nw, ++q_it) {
        const uint32_t hf = task / n_qb, qb = task - hf * n_qb;
        const uint32_t gm = qb >> 2, r0 = (qb & 3u) * 16u, t0 = qb << 4;
        const uint32_t gm_base = sc.proj_out_addr + (gm >> 3) * (66u * TT_MM_BF16_BLOCK_BYTES);
        const uint32_t nt_rp = (t0 < valid_len) ? ((valid_len - t0 < 16u) ? (valid_len - t0) : 16u) : 0u;
        if (nt_rp == 0u) continue;
        const uint32_t o_sl = q_it & 1u, cur_out = q_out_l1 + o_sl * 24576u;
        const uint32_t wr_id = o_sl ? ID_OUT_WR : (ID_OUT_WR - 1u);
        auto issue_qh = [&](uint32_t ql, uint32_t dst_r, uint32_t sl_id) {
            const uint32_t qh = hf * 3u + ql, id_base = sl_id * 2u;
            for (uint32_t f = 0u; f < 16u; ++f) {
                const uint32_t s = qh * 16u + f, gn = s >> 2, fc = s & 3u;
                noc_read_async(g_cfg.dram_noc0[gm & 7u], gm_base + gn * 8192u + (fc * 64u + r0) * 32u,
                               dst_r + f * 512u, 512u, id_base + (f >> 3), (w + f) & 3u);
            }
        };
        const uint32_t rp_pos0 = g_pack.active ? (pos0 + (t0 % g_pack.seg_len)) : (pos0 + t0);
        noc_read_async(g_cfg.dram_noc0[0], gd.rope_addr + rp_pos0 * 256u, rp_l1, nt_rp * 256u, ID_AUX1, 0u);
        issue_qh(0u, q_raw_l1, 0u);
        noc_wait_id(NOC0_BASE, ID_AUX1);
        const auto *rpu = (const uint32_t *)rp_l1;
        auto *csu = (uint32_t *)cs_l1;
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t *rr = rpu + ((r < nt_rp) ? r : 0u) * 64u;
            for (uint32_t l = 0u; l < 16u; ++l) {
                csu[(0u * 16u + r) * 16u + l] = rr[0u + l];
                csu[(1u * 16u + r) * 16u + l] = rr[16u + l];
                csu[(2u * 16u + r) * 16u + l] = rr[32u + l];
                csu[(3u * 16u + r) * 16u + l] = rr[48u + l];
            }
        }
        FENCE_L1();
        pf_vec_restore_f32_unpack();
        pf_vec_unpack_f32(cs_l1, 16u, 256u); // Dst[256..319] = c0, c1, s0, s1 (persists across all 3 heads!)
        wait_tensix(WAIT_UNPACK0);
        if (q_it >= 2u) noc_wait_id(NOC1_BASE, wr_id);

        for (uint32_t ql = 0u; ql < 3u; ++ql) {
            const uint32_t rsl = ql & 1u, cur_raw = q_raw_l1 + rsl * 8192u;
            if (ql + 1u < 3u) issue_qh(ql + 1u, q_raw_l1 + (rsl ^ 1u) * 8192u, rsl ^ 1u);
            noc_wait_id(NOC0_BASE, rsl * 2u);
            noc_wait_id(NOC0_BASE, rsl * 2u + 1u);

            // Single-pass `Dst[0..255]`: unpack ALL 16 faces ONCE -> sumsq -> Dst[384..399] -> norm + RoPE in-place!
            pf_vec_set_pack_fmt(false);
            for (uint32_t f0 = 0u; f0 < 16u; f0 += 4u) {
                const uint32_t db = f0 * 16u;
                if (f0 == 0u) pf_vec_unpack_bf16(cur_raw, 64u, db);
                else pf_vec_unpack_bf16_fast(cur_raw + f0 * 512u, 64u, db);
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                for (uint32_t b = 0u; b < 4u; ++b) {
                    if (f0 == 0u) {
                        TTI_SFPLOAD(0u, 3u, 0u, 0u);  TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 16u); TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 32u); TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 48u); TTI_SFPMAD(1u, 1u, 0u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 384u);
                        TTI_SFPLOAD(0u, 3u, 0u, 2u);  TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 18u); TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 34u); TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 50u); TTI_SFPMAD(1u, 1u, 0u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 386u);
                    } else {
                        TTI_SFPLOAD(0u, 3u, 0u, 384u);
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db));       TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 16u)); TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 32u)); TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 48u)); TTI_SFPMAD(1u, 1u, 0u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 384u);
                        TTI_SFPLOAD(0u, 3u, 0u, 386u);
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 2u));  TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 18u)); TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 34u)); TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 50u)); TTI_SFPMAD(1u, 1u, 0u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 386u);
                    }
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            }
            for (uint32_t b = 0u; b < 4u; ++b) {
                TTI_SFPLOAD(0u, 3u, 0u, 384u); TTI_SFPLOAD(1u, 3u, 0u, 386u);
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u); pf_vec_hreduce8_lreg0();
                TTI_SFPSTORE(0u, 3u, 0u, 384u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            pf_vec_pack(384u, 4u, ir_l1);
            wait_tensix(WAIT_PACK);
            FENCE();
            auto *irp = (float *)ir_l1;
            for (uint32_t r = 0u; r < 16u; ++r) {
                // Fold exact `0.0625 = 2^-4` (zero BF16 mantissa loss!) directly into Q!
                const float ir = (t0 + r < valid_len)
                                     ? (q38_rsqrtf(irp[r * 16u] * (1.0f / 256.0f) + 1e-6f) * 0.0625f)
                                     : 0.0f;
                float *row = irp + r * 16u;
                row[0] = row[1] = row[2] = row[3] = row[4] = row[5] = row[6] = row[7] = ir;
                row[8] = row[9] = row[10] = row[11] = row[12] = row[13] = row[14] = row[15] = ir;
            }
            FENCE_L1();
            pf_vec_restore_f32_unpack();
            pf_vec_unpack_f32(ir_l1, 4u, 384u);
            wait_tensix(WAIT_UNPACK0);
            pf_vec_set_pack_fmt(true);
            for (uint32_t f = 0u; f < 16u; ++f) {
                const uint32_t wr = 320u + f * 4u, dr = f * 16u;
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, wr));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, wr + 2u));
                for (uint32_t b = 0u; b < 4u; ++b) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
                    TTI_SFPLOAD(1u, 3u, 0u, 384u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u); TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr + 2u));
                    TTI_SFPLOAD(1u, 3u, 0u, 386u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u); TTI_SFPMUL(0u, 3u, 9u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr + 2u));
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                if (f == 3u) {
                    for (uint32_t pr = 0u; pr < 2u; ++pr) {
                        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                        for (uint32_t b = 0u; b < 4u; ++b) {
                            const uint32_t r0d = pr * 16u, r1d = (pr + 2u) * 16u;
                            const uint32_t cr = 256u + pr * 16u, sr = 288u + pr * 16u;
                            for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r0d + eo));
                                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r1d + eo));
                                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, cr + eo));
                                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, sr + eo));
                                TTI_SFPMUL(0u, 2u, 9u, 4u, 0u); TTI_SFPMUL(1u, 3u, 9u, 5u, 0u);
                                TTI_SFPADD(10u, 4u, 5u, 4u, 2u);
                                TTI_SFPMUL(1u, 2u, 9u, 5u, 0u); TTI_SFPMAD(0u, 3u, 5u, 5u, 0u);
                                tensix_instruction(TT_OP_SFPSTORE(4u, 3u, 0u, r0d + eo));
                                tensix_instruction(TT_OP_SFPSTORE(5u, 3u, 0u, r1d + eo));
                            }
                            TTI_INCRWC(0u, 4u, 0u, 0u);
                        }
                        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    }
                    for (uint32_t sub = 0u; sub < 4u; ++sub)
                        pf_vec_pack(sub * 16u, 4u, cur_out + sub * 1536u + ql * 512u);
                } else if (f >= 4u) {
                    pf_vec_pack(dr, 4u, cur_out + f * 1536u + ql * 512u);
                }
            }
            wait_tensix(WAIT_PACK);
            FENCE();
        }
        const uint32_t dst = sc.aux_work_addr + kQsaQNormOff + ((hf * qb_per_ch) + (qb >> 3)) * 24576u;
        noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[qb & 7u], dst, cur_out, 24576u, wr_id, w & 3u);
    }
    noc_wait_id(NOC1_BASE, ID_OUT_WR);
    noc_wait_id(NOC1_BASE, ID_OUT_WR - 1u);
    }

    // 1b+1c FUSED: Double-buffered 4-CPU `Idx_Q[4]`, contiguous `K/V/Idx_K` (ZERO scalar copy!) + in-L1 `idx_k` pool!
    const bool need_idx_q =
        !kv_only && (valid_len > 0u) &&
        (((pos0 + (g_pack.active ? g_pack.seg_len : valid_len) - 1u) >> 2) > TT_Q38_IDX_TOP_BLOCKS);
    const bool shard_idx = (g_cfg.num_chips == 4u) && ((seq_len & 255u) == 0u);
    const bool fuse_kv = ((pos0 & 3u) == 0u);
    const uint32_t end_pos = pos0 + valid_len;
    const uint32_t blk0 = pos0 >> 2, blk_end = end_pos >> 2;
    const uint32_t raw_b0 = TT_PF_L1_ARENA_ADDR + 0x30000u; // 2 x 20 KB double-buffered raw 1b faces!
    const uint32_t raw_b1 = TT_PF_L1_ARENA_ADDR + 0x35000u;
    const uint32_t rp_b0 = TT_PF_L1_ARENA_ADDR + 0x3A000u;  // 2 x 2 KB double-buffered RoPE!
    const uint32_t rp_b1 = TT_PF_L1_ARENA_ADDR + 0x3A800u;
    const uint32_t out_b = TT_PF_L1_ARENA_ADDR + 0x20000u;  // 28 KB: iq(8K)+k(8K)+v(8K)+ik(4K)
    const uint32_t pkg_b = TT_PF_L1_ARENA_ADDR + 0x28000u;  // 2 x 4 KB: 2 BFP8 KV blocks + 512 B pooled idx_k BF16!
    const uint32_t ik_bf = TT_PF_L1_ARENA_ADDR + 0x2A000u;  // 2 x 256 B pooled BF16 idx_k!
    const uint32_t tail_tmp = TT_PF_L1_ARENA_ADDR + 0x2B000u; // 3 x 2560 B = 7.6 KB tail staging for valid_len % 4!
    const bool kv10 = kv_only && (ld.proj_n_blocks == 10u);
    const uint32_t proj_nb = kv10 ? 10u : 66u;
    auto issue_1b = [&](uint32_t qb8_i, uint32_t sl) {
        const uint32_t gm = qb8_i >> 3, r0 = (qb8_i & 7u) * 8u, t0 = qb8_i << 3;
        const uint32_t iq_owner = g_pack.active ? (t0 / (seq_len >> 2)) : (gm & 3u);
        const bool my_iq = need_idx_q && (!shard_idx || (iq_owner == g_cfg.chip_idx)) && (t0 < valid_len);
        const uint32_t gm_base = sc.proj_out_addr + (gm >> 3) * (proj_nb * TT_MM_BF16_BLOCK_BYTES);
        const uint32_t nt_rp8 = (t0 < valid_len) ? ((valid_len - t0 < 8u) ? (valid_len - t0) : 8u) : 0u;
        const uint32_t r_dst = sl ? raw_b1 : raw_b0, p_dst = sl ? rp_b1 : rp_b0;
        // Stripe across 4 IDs/slot (0..3 for sl=0, 4..7 for sl=1 -> <= 8/ID with up to 32 concurrent overlapped reads!).
        const uint32_t id_base = sl * 4u;
        uint32_t cnt = 0u;
        auto push_rd = [&](uint32_t coord, uint32_t addr, uint32_t dst, uint32_t bytes, uint32_t vc) {
            const uint32_t id = id_base + ((cnt >> 3) & 3u);
            if (cnt >= 32u && (cnt & 7u) == 0u) noc_wait_id(NOC0_BASE, id);
            noc_read_async(coord, addr, dst, bytes, id, vc);
            ++cnt;
        };
        const uint32_t rp8_pos0 = g_pack.active ? (pos0 + (t0 % g_pack.seg_len)) : (pos0 + t0);
        if (nt_rp8 > 0u) push_rd(g_cfg.dram_noc0[0], gd.rope_addr + rp8_pos0 * 256u, p_dst, nt_rp8 * 256u, 0u);
        for (uint32_t fi = 0u; fi < 72u; ++fi) {
            if (!my_iq && fi >= 32u && fi < 64u) continue;
            const uint32_t s = kv10 ? ((fi < 32u) ? fi : (32u + (fi - 64u))) : (192u + fi);
            const uint32_t gn = s >> 2, fc = s & 3u;
            push_rd(g_cfg.dram_noc0[gm & 7u], gm_base + gn * 8192u + (fc * 64u + r0) * 32u, r_dst + fi * 256u, 256u,
                    (w + fi) & 3u);
        }
    };
    auto wait_1b = [&](uint32_t sl) {
        const uint32_t id_base = sl * 4u;
        for (uint32_t d = 0u; d < 4u; ++d) noc_wait_id(NOC0_BASE, id_base + d);
    };
    if (w < n_qb8) {
        if (!g_trisc_running) pf_trisc_hw_init_and_start();
        if (fuse_kv) pf_pack_kv4_bfp8_setup();
        issue_1b(w, 0u);
    }
    uint32_t it_1b = 0u;
    for (uint32_t qb8 = w; qb8 < n_qb8; qb8 += nw, ++it_1b) {
        const uint32_t sl = it_1b & 1u, gm = qb8 >> 3, t0 = qb8 << 3;
        const uint32_t iq_owner = g_pack.active ? (t0 / (seq_len >> 2)) : (gm & 3u);
        const bool my_iq = need_idx_q && (!shard_idx || (iq_owner == g_cfg.chip_idx)) && (t0 < valid_len);
        const uint32_t nt_rp8 = (t0 < valid_len) ? ((valid_len - t0 < 8u) ? (valid_len - t0) : 8u) : 0u;
        const uint32_t cur_raw = sl ? raw_b1 : raw_b0, cur_rp = sl ? rp_b1 : rp_b0;
        if (qb8 + nw < n_qb8) issue_1b(qb8 + nw, sl ^ 1u);
        wait_1b(sl);
        if (it_1b > 0u) noc_wait_id(NOC1_BASE, ID_OUT_WR);
        FENCE();

        // 4-CPU parallel `r = 0..7` writing contiguous `K[8][256]`, `V[8][256]`, `IdxK[8][128]` (ZERO scalar copy!)
        const uint32_t p_base = (nt_rp8 << 8) | ((my_iq ? 1u : 0u) << 16);
        const uint32_t s0 = trisc_issue(0u, TT_MM_TRISC_QSA_PREP1B, cur_raw, out_b, cur_rp, p0_l1, p_base | 2u | (4u << 4));
        const uint32_t s1 = trisc_issue(1u, TT_MM_TRISC_QSA_PREP1B, cur_raw, out_b, cur_rp, p0_l1, p_base | 4u | (6u << 4));
        const uint32_t s2 = trisc_issue(2u, TT_MM_TRISC_QSA_PREP1B, cur_raw, out_b, cur_rp, p0_l1, p_base | 6u | (8u << 4));
        const auto *rp = (const float *)cur_rp;
        auto *iq_out = (uint16_t *)out_b;
        const uint32_t k_base = out_b + 0x02000u, v_base = out_b + 0x04000u, ik_base = out_b + 0x06000u;
        for (uint32_t r = 0u; r < 2u; ++r) {
            const bool ok = (r < nt_rp8);
            auto *kf = (float *)(k_base + r * 1024u);
            auto *vf = (float *)(v_base + r * 1024u);
            auto *ikf = (float *)(ik_base + r * 512u);
            for (uint32_t f = 0u; f < 16u; ++f) {
                const auto *kp = (const uint16_t *)(cur_raw + f * 256u + r * 32u);
                const auto *vp = (const uint16_t *)(cur_raw + (16u + f) * 256u + r * 32u);
                for (uint32_t l = 0u; l < 16u; ++l) {
                    kf[f * 16u + l] = ok ? q38_bf16_to_f32(kp[l]) : 0.0f;
                    vf[f * 16u + l] = ok ? q38_bf16_to_f32(vp[l]) : 0.0f;
                }
            }
            if (ok) pf_qsa_norm_rope_f32(kf, kn_w, 256u, rp + r * 64u);
            for (uint32_t f = 0u; f < 8u; ++f) {
                const auto *ikp = (const uint16_t *)(cur_raw + (64u + f) * 256u + r * 32u);
                for (uint32_t l = 0u; l < 16u; ++l) ikf[f * 16u + l] = ok ? q38_bf16_to_f32(ikp[l]) : 0.0f;
            }
            if (my_iq) {
                for (uint32_t ih = 0u; ih < 4u; ++ih) {
                    float iqv[128];
                    if (ok) {
                        for (uint32_t f = 0u; f < 8u; ++f) {
                            const auto *qp = (const uint16_t *)(cur_raw + (32u + ih * 8u + f) * 256u + r * 32u);
                            for (uint32_t l = 0u; l < 16u; ++l) iqv[f * 16u + l] = q38_bf16_to_f32(qp[l]);
                        }
                        pf_qsa_norm_rope_f32(iqv, iqn_w, 128u, rp + r * 64u);
                    } else {
                        for (uint32_t d = 0u; d < 128u; ++d) iqv[d] = 0.0f;
                    }
                    const uint32_t sub4 = r >> 2, row16 = (r & 3u) * 4u + ih;
                    for (uint32_t f = 0u; f < 8u; ++f) {
                        uint16_t *dp = iq_out + sub4 * 2048u + f * 256u + row16 * 16u;
                        for (uint32_t l = 0u; l < 16u; ++l) dp[l] = q38_f32_to_bf16(iqv[f * 16u + l]);
                    }
                }
            }
        }
        trisc_wait(0u, s0);
        trisc_wait(1u, s1);
        trisc_wait(2u, s2);
        FENCE_L1();
        if (my_iq) {
            noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[qb8 & 7u],
                               sc.aux_work_addr + kQsaIqNormOff + (qb8 >> 3) * 8192u, out_b, 8192u, ID_OUT_WR, true,
                               w & 3u);
        }
        if (fuse_kv) {
            const uint32_t seg_u = g_pack.active ? (t0 / g_pack.seg_len) : 0u;
            const uint32_t lt0 = g_pack.active ? (t0 - seg_u * g_pack.seg_len) : t0;
            const uint32_t st_off = g_pack.active ? (g_pack.uslot[seg_u] * ld.state_slot_stride) : 0u;
            const uint32_t ik_base_slot = g_pack.active ? (seg_u * (g_pack.seg_len >> 5)) : 0u;
            for (uint32_t b2 = 0u; b2 < 2u; ++b2) {
                const uint32_t rb = b2 * 4u;
                if (t0 + rb + 4u <= valid_len) {
                    const uint32_t blk = ((pos0 + lt0) >> 2) + b2;
                    const uint32_t cur_pkg = pkg_b + b2 * 2560u;
                    // Hardware BFP8 KV pack directly from contiguous `k_base`/`v_base` overlapped with in-L1 `idx_k` pool+norm+RoPE!
                    pf_pack_kv4_bfp8_half_fast(k_base + b2 * 4096u, cur_pkg, 0u);
                    pf_pack_kv4_bfp8_half_fast(v_base + b2 * 4096u, cur_pkg + TT_Q38_KV_BFP8_HALF_BYTES, 64u);
                    float pooled[128]{};
                    const auto *ik0 = (const float *)(ik_base + (rb + 0u) * 512u);
                    const auto *ik1 = (const float *)(ik_base + (rb + 1u) * 512u);
                    const auto *ik2 = (const float *)(ik_base + (rb + 2u) * 512u);
                    const auto *ik3 = (const float *)(ik_base + (rb + 3u) * 512u);
                    for (uint32_t d = 0u; d < 128u; ++d) pooled[d] = 0.25f * (ik0[d] + ik1[d] + ik2[d] + ik3[d]);
                    pf_qsa_norm_rope_f32(pooled, ikn_w, 128u, rp + rb * 64u);
                    auto *ik_o = (uint16_t *)(ik_bf + b2 * 256u);
                    for (uint32_t d = 0u; d < 128u; ++d) ik_o[d] = q38_f32_to_bf16(pooled[d]);
                    wait_tensix(WAIT_PACK);
                    FENCE_L1();
                    noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[blk & 7u],
                                       ld.state_addr + st_off + (blk >> 3) * TT_Q38_KV_BFP8_BLK_BYTES, cur_pkg,
                                       TT_Q38_KV_BFP8_BLK_BYTES, ID_OUT_WR, true, (w + b2) & 3u);
                    // Stage ready 256 B BF16 `idx_k` contiguously in dead `kQsaSelOff` -> 1d reads 16 blocks in ONE 4KB read!
                    noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[blk & 7u],
                                       sc.aux_work_addr + kQsaSelOff + (ik_base_slot + ((blk >> 3) - (blk0 >> 3))) * 256u,
                                       ik_bf + b2 * 256u, 256u, ID_OUT_WR, true, (w + b2 + 1u) & 3u);
                } else {
                    for (uint32_t s = 0u; s < 4u && t0 + rb + s < valid_len; ++s) {
                        const uint32_t t = t0 + rb + s;
                        auto *dst_t = (uint32_t *)(tail_tmp + s * 2560u);
                        const auto *sk = (const uint32_t *)(k_base + (rb + s) * 1024u);
                        const auto *sv = (const uint32_t *)(v_base + (rb + s) * 1024u);
                        const auto *si = (const uint32_t *)(ik_base + (rb + s) * 512u);
                        for (uint32_t u = 0u; u < 256u; ++u) { dst_t[u] = sk[u]; dst_t[256u + u] = sv[u]; }
                        for (uint32_t u = 0u; u < 128u; ++u) dst_t[512u + u] = si[u];
                        FENCE_L1();
                        noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[t & 7u],
                                           sc.aux_work_addr + kQsaKvRawOff + (t >> 3) * 2560u,
                                           tail_tmp + s * 2560u, 2560u, ID_OUT_WR, true, (w + s) & 3u);
                    }
                }
            }
        } else {
            for (uint32_t r = 0u; r < 8u; ++r) {
                const uint32_t t = t0 + r;
                auto *dst_t = (uint32_t *)tail_tmp;
                const auto *sk = (const uint32_t *)(k_base + r * 1024u);
                const auto *sv = (const uint32_t *)(v_base + r * 1024u);
                const auto *si = (const uint32_t *)(ik_base + r * 512u);
                for (uint32_t u = 0u; u < 256u; ++u) { dst_t[u] = sk[u]; dst_t[256u + u] = sv[u]; }
                for (uint32_t u = 0u; u < 128u; ++u) dst_t[512u + u] = si[u];
                FENCE_L1();
                noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[t & 7u],
                                   sc.aux_work_addr + kQsaKvRawOff + (t >> 3) * 2560u, tail_tmp, 2560u,
                                   ID_OUT_WR, true, (w + r) & 3u);
                noc_wait_id(NOC1_BASE, ID_OUT_WR);
            }
        }
    }
    if (it_1b > 0u) noc_wait_id(NOC1_BASE, ID_OUT_WR);
    if (fuse_kv && w < n_qb8) cfg(68u, 0u);
    pf_sync_chip();

    // 1c. Fallback KV pack ONLY when `(pos0 & 3) != 0` (chunk-unaligned pos0)!
    const uint32_t k4_l1 = raw_l1, v4_l1 = raw_l1 + 4096u;
    const auto *pre_tail = (const PfQsaTail *)tail_l1;
    if (!fuse_kv) {
        if (blk0 + w < blk_end)
            pf_pack_kv4_bfp8_setup();
        for (uint32_t blk = blk0 + w; blk < blk_end; blk += nw) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t p = blk * 4u + s;
                if (p < pos0) {
                    const auto *sk = (const uint32_t *)pre_tail->k[s];
                    const auto *sv = (const uint32_t *)pre_tail->v[s];
                    auto *dk = (uint32_t *)(k4_l1 + s * 1024u);
                    auto *dv = (uint32_t *)(v4_l1 + s * 1024u);
                    for (uint32_t u = 0u; u < 256u; ++u) { dk[u] = sk[u]; dv[u] = sv[u]; }
                } else {
                    const uint32_t t = p - pos0;
                    noc_read_async(g_cfg.dram_noc0[t & 7u], sc.aux_work_addr + kQsaKvRawOff + (t >> 3) * 2560u,
                                   k4_l1 + s * 1024u, 1024u, ID_AUX0, s);
                    noc_read_async(g_cfg.dram_noc0[t & 7u], sc.aux_work_addr + kQsaKvRawOff + (t >> 3) * 2560u + 1024u,
                                   v4_l1 + s * 1024u, 1024u, ID_AUX0, s);
                }
            }
            noc_wait_id(NOC0_BASE, ID_AUX0);
            FENCE_L1();
            pf_pack_kv4_bfp8_half_fast(k4_l1, out_l1, 0u);
            pf_pack_kv4_bfp8_half_fast(v4_l1, out_l1 + TT_Q38_KV_BFP8_HALF_BYTES, 64u);
            wait_tensix(WAIT_PACK);
            FENCE();
            noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[blk & 7u],
                               ld.state_addr + (blk >> 3) * TT_Q38_KV_BFP8_BLK_BYTES, out_l1, TT_Q38_KV_BFP8_BLK_BYTES,
                               ID_OUT_WR, true, w & 3u);
            noc_wait_id(NOC1_BASE, ID_OUT_WR);
        }
        if (blk0 + w < blk_end) cfg(68u, 0u);
    }

    // 1d. Pack `ld.idx_k_addr` by `(ch, group)` — looped over `n_segs` for packed waves!
    const uint32_t n_su = g_pack.active ? g_pack.n_segs : 1u;
    const uint32_t b0_su = g_pack.active ? (pos0 >> 2) : blk0;
    const uint32_t b1_su = g_pack.active ? ((pos0 + g_pack.seg_len) >> 2) : blk_end;
    const uint32_t g0 = (b0_su >> 3) >> 4, g1 = ((b1_su > 0u ? (b1_su - 1u) : 0u) >> 3) >> 4;
    const uint32_t n_grps = (b1_su > b0_su) ? (g1 - g0 + 1u) : 0u;
    for (uint32_t su = 0u; su < n_su; ++su) {
    const uint32_t ik_dst_base = ld.idx_k_addr + (g_pack.active ? g_pack.uslot[su] * ld.aux_slot_stride : 0u);
    const uint32_t ik_stg_base = g_pack.active ? (su * (g_pack.seg_len >> 5)) : 0u;
    for (uint32_t task = w; task < 8u * n_grps; task += nw) {
        const uint32_t ch = task & 7u, g = g0 + (task >> 3);
        const uint32_t b_first = ((g << 4) << 3) + ch;
        const uint32_t b_last = (((g << 4) + 15u) << 3) + ch;
        if (b_last < b0_su || b_first >= b1_su)
            continue;
        if (b_first < b0_su || b_last >= b1_su) {
            noc_read_sync(g_cfg.dram_noc0[ch], ik_dst_base + g * 4096u, out_l1, 4096u);
        } else {
            auto *zp = (uint32_t *)out_l1;
            for (uint32_t u = 0u; u < 1024u; ++u)
                zp[u] = 0u;
        }
        auto *tiles16 = (uint16_t *)out_l1;
        if (fuse_kv) {
            uint32_t r_lo = 16u, r_hi = 0u;
            for (uint32_t row = 0u; row < 16u; ++row) {
                const uint32_t blk = (((g << 4) + row) << 3) + ch;
                if (blk >= b0_su && blk < b1_su) {
                    if (r_lo == 16u) r_lo = row;
                    r_hi = row + 1u;
                }
            }
            if (r_lo < r_hi) {
                const uint32_t idx0 = ik_stg_base + ((g << 4) + r_lo) - (b0_su >> 3);
                noc_read_sync(g_cfg.dram_noc0[ch], sc.aux_work_addr + kQsaSelOff + idx0 * 256u, raw_l1,
                              (r_hi - r_lo) * 256u);
                const auto *src_ik = (const uint16_t *)raw_l1;
                for (uint32_t row = r_lo; row < r_hi; ++row) {
                    const uint16_t *rv = src_ik + (row - r_lo) * 128u;
                    for (uint32_t kt = 0u; kt < 8u; ++kt) {
                        uint16_t *tile = tiles16 + kt * 256u;
                        for (uint32_t i = 0u; i < 16u; ++i)
                            tile[i * 16u + row] = rv[kt * 16u + i];
                    }
                }
            }
        } else {
            for (uint32_t row = 0u; row < 16u; ++row) {
                const uint32_t blk = (((g << 4) + row) << 3) + ch;
                if (blk < b0_su || blk >= b1_su)
                    continue;
                noc_read_async(g_cfg.dram_noc0[0], gd.rope_addr + (blk * 4u) * 256u, rp_l1, 256u, ID_AUX1, 0u);
                float pooled[128]{};
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t p = blk * 4u + s;
                    if (p < pos0) {
                        for (uint32_t d = 0u; d < 128u; ++d)
                            pooled[d] += 0.25f * pre_tail->idx_k[s][d];
                    } else {
                        const uint32_t t = p - pos0;
                        noc_read_async(g_cfg.dram_noc0[t & 7u], sc.aux_work_addr + kQsaKvRawOff + (t >> 3) * 2560u + 2048u,
                                       raw_l1 + s * 512u, 512u, ID_AUX0, s);
                    }
                }
                noc_wait_id(NOC0_BASE, ID_AUX0);
                noc_wait_id(NOC0_BASE, ID_AUX1);
                for (uint32_t s = 0u; s < 4u; ++s) {
                    if (blk * 4u + s >= pos0) {
                        const auto *ik = (const float *)(raw_l1 + s * 512u);
                        for (uint32_t d = 0u; d < 128u; ++d)
                            pooled[d] += 0.25f * ik[d];
                    }
                }
                pf_qsa_norm_rope_f32(pooled, ikn_w, 128u, (const float *)rp_l1);
                for (uint32_t kt = 0u; kt < 8u; ++kt) {
                    uint16_t *tile = tiles16 + kt * 256u;
                    for (uint32_t i = 0u; i < 16u; ++i)
                        tile[i * 16u + row] = q38_f32_to_bf16(pooled[kt * 16u + i]);
                }
            }
        }
        FENCE_L1();
        noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[ch], ik_dst_base + g * 4096u, out_l1, 4096u, ID_OUT_WR, true,
                           w & 3u);
        noc_wait_id(NOC1_BASE, ID_OUT_WR);
    }
    }

    // 1e. Root writes exact final `QsaTail` (`end_pos & 3` tokens) directly to `ld.aux_state_addr`!
    if (g_cfg.is_root) {
        if (g_pack.active) {
            for (uint32_t u = 0u; u < sizeof(PfQsaTail) / 4u; ++u)
                ((uint32_t *)out_l1)[u] = 0u;
            FENCE_L1();
            for (uint32_t su = 0u; su < g_pack.n_segs; ++su) {
                const uint32_t us = g_pack.uslot[su];
                noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[us & 7u],
                                     ld.aux_state_addr + (us >> 3) * sizeof(PfQsaTail), out_l1, sizeof(PfQsaTail),
                                     ID_OUT_WR, 0u);
                noc_wait_id(NOC1_BASE, ID_OUT_WR);
            }
        } else {
        const uint32_t tail_n = end_pos & 3u;
        const uint32_t tail_p0 = end_pos & ~3u;
        auto *ft = (PfQsaTail *)out_l1;
        for (uint32_t u = 0u; u < sizeof(PfQsaTail) / 4u; ++u)
            ((uint32_t *)out_l1)[u] = 0u;
        for (uint32_t s = 0u; s < tail_n; ++s) {
            const uint32_t p = tail_p0 + s;
            if (p < pos0) {
                for (uint32_t d = 0u; d < 256u; ++d) {
                    ft->k[s][d] = pre_tail->k[s][d];
                    ft->v[s][d] = pre_tail->v[s][d];
                }
                for (uint32_t d = 0u; d < 128u; ++d)
                    ft->idx_k[s][d] = pre_tail->idx_k[s][d];
            } else {
                const uint32_t t = p - pos0;
                noc_read_sync(g_cfg.dram_noc0[t & 7u], sc.aux_work_addr + kQsaKvRawOff + (t >> 3) * 2560u, raw_l1,
                              2560u);
                const auto *kf = (const float *)raw_l1;
                const auto *vf = (const float *)(raw_l1 + 1024u);
                const auto *ikf = (const float *)(raw_l1 + 2048u);
                for (uint32_t d = 0u; d < 256u; ++d) {
                    ft->k[s][d] = kf[d];
                    ft->v[s][d] = vf[d];
                }
                for (uint32_t d = 0u; d < 128u; ++d)
                    ft->idx_k[s][d] = ikf[d];
            }
        }
        FENCE_L1();
        noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[tail_ch & 7u], ld.aux_state_addr, out_l1, sizeof(PfQsaTail),
                             ID_OUT_WR, 0u);
        noc_wait_id(NOC1_BASE, ID_OUT_WR);
        }
    }
    pf_sync_chip();
}

} // namespace q38pf
