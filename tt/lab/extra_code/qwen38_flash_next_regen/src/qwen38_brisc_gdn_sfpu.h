// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Tensix 32-wide FP32 SFPU `Dst` GDN Linear-Attention recurrence kernel (Wave 5B):
// Holds the entire [16 V-cols x 128 K-dims] (8192 B) FP32 state slice in Dst[0..127],
// k_norm[128] in Dst[128..135], q_norm[128] in Dst[136..143], and reduces all 16 V-cols
// in-place via SFPTRANSP + SFPSHFT2 (zero uncached L1 state reads/writes!).
#pragma once

#include "qwen38_brisc_mvmul.h"

namespace q38fw {

template<uint32_t Reg> static inline void sfpu_load_f32_imm(float val) {
    const uint32_t bits = q38_f32_to_u32(val);
    tensix_instruction(TT_OP_SFPLOADI(Reg, 8u, bits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(Reg, 10u, bits & 0xFFFFu));
}

static inline void gdn_sfpu_setup() {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(18u, 1u);
    cfg(70u, 0x00000001u); // FP32 pack output
    cfg(71u, 0u);
    cfg(12u, 64u << 16); // pack source Y stride = 64 B (FP32)

    cfg(64u, (64u << 16) | 0x10u | fp32);
    cfg(65u, 1u); // y_dim = 1, z_dim = 0
    cfg(72u, fp32 | (1u << 11)); // unpack_to_dst = 1
    cfg(73u, 0x11u);
    cfg(86u, (64u << 16) | 64u);
    TTI_SETC16(5u, 0u); // SRCA_SET_SetOvrdWithAddr = 0 for unpack_to_dst
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 1u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
    TTI_SETADC(4u, 0u, 1u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
}

static inline void gdn_sfpu_reduce16_to_dst144() {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint32_t base = 144u + g * 8u;
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, base + 0u));
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, base + 2u));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, base + 4u));
        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, base + 6u));
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
        TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        // Reduce 8 lanes within each subvector row via SHFLROR1 (Mod1 == 3);
        // BH silicon requires 1 SFPNOP between MAD/SFPADD write and SFPSHFT2 read!
        TTI_SFPNOP;
        TTI_SFPSHFT2(0u, 0u, 1u, 3u);
        TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
        TTI_SFPNOP;
        TTI_SFPSHFT2(0u, 0u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
        TTI_SFPNOP;
        TTI_SFPSHFT2(0u, 0u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 144u + g * 4u));
    }
}

static inline void gdn_sfpu_pack_dst_blocks(uint32_t dst_start_row, uint32_t blocks, uint32_t out_l1) {
    set_base_cfg(L1Base::Pack, out_l1);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_start_row));
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    for (uint32_t b = 1u; b < blocks; ++b) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    wait_tensix(WAIT_PACK);
}

// Run 1 row of GDN recurrence on Dst[0..127] (state already unpacked into Dst[0..127]).
// `kq_l1` must be at `state_l1 + 8192u` holding [k_norm[128], q_norm[128]] (1024 B).
// `red_l1` must have 1024 B scratch (e.g. `state_l1 + 9216u`).
static inline float gdn_sfpu_step_row(uint32_t state_l1, uint32_t red_l1, float am1, float beta,
                                      const uint16_t *v_row, float *o_row) {
    // Unpack [k_norm[128], q_norm[128]] (4 blocks = 1024 B) from state_l1 + 8192 (block 32) into Dst[128..143].
    set_base_cfg(L1Base::Unpack0, state_l1);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
    FENCE();
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, 4u * 64u - 1u));
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 32u));
    tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, 128u * 4u));
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);

    // Pass 1: S = fma(am1, S, S) and p[v] = dot(k, S[v]) across all 16 V-cols!
    sfpu_load_f32_imm<3u>(am1);
    TTI_SFPLOAD(4u, 3u, 0u, 128u);
    TTI_SFPLOAD(5u, 3u, 0u, 130u);
    TTI_SFPLOAD(6u, 3u, 0u, 132u);
    TTI_SFPLOAD(7u, 3u, 0u, 134u);
    for (uint32_t v = 0u; v < 16u; ++v) {
        const uint32_t db = v * 8u;
        TTI_SFPLOADI(0u, 0u, 0u);
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 0u));
        TTI_SFPMAD(3u, 1u, 1u, 1u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, db + 0u));
        TTI_SFPMAD(4u, 1u, 0u, 0u, 0u);

        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 2u));
        TTI_SFPMAD(3u, 1u, 1u, 1u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, db + 2u));
        TTI_SFPMAD(5u, 1u, 0u, 0u, 0u);

        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 4u));
        TTI_SFPMAD(3u, 1u, 1u, 1u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, db + 4u));
        TTI_SFPMAD(6u, 1u, 0u, 0u, 0u);

        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 6u));
        TTI_SFPMAD(3u, 1u, 1u, 1u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, db + 6u));
        TTI_SFPMAD(7u, 1u, 0u, 0u, 0u);

        const uint32_t pb = 144u + (v >> 1) * 4u + (v & 1u) * 2u;
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, pb));
    }
    gdn_sfpu_reduce16_to_dst144();
    gdn_sfpu_pack_dst_blocks(144u, 4u, red_l1);
    FENCE();

    const auto *red_f = (const float *)red_l1;
    float delta[16];
    for (uint32_t g = 0u; g < 4u; ++g) {
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t v = g * 4u + r;
            const float pred = red_f[g * 64u + r * 16u];
            delta[v] = (q38_bf16_to_f32(v_row[v]) - pred) * beta;
        }
    }

    // Pass 2: S = fma(k, delta[v], S) and o[v] = dot(q, S[v]) across all 16 V-cols!
    // Reload k into L4..L7 (SFPTRANSP transposed L4..L7) and load q on the fly from Dst[136..143]!
    TTI_SFPLOAD(4u, 3u, 0u, 128u);
    TTI_SFPLOAD(5u, 3u, 0u, 130u);
    TTI_SFPLOAD(6u, 3u, 0u, 132u);
    TTI_SFPLOAD(7u, 3u, 0u, 134u);
    for (uint32_t v = 0u; v < 16u; ++v) {
        const uint32_t db = v * 8u;
        sfpu_load_f32_imm<3u>(delta[v]);
        TTI_SFPLOADI(0u, 0u, 0u);

        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 0u));
        TTI_SFPMAD(4u, 3u, 1u, 1u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, db + 0u));
        TTI_SFPLOAD(2u, 3u, 0u, 136u);
        TTI_SFPMAD(2u, 1u, 0u, 0u, 0u);

        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 2u));
        TTI_SFPMAD(5u, 3u, 1u, 1u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, db + 2u));
        TTI_SFPLOAD(2u, 3u, 0u, 138u);
        TTI_SFPMAD(2u, 1u, 0u, 0u, 0u);

        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 4u));
        TTI_SFPMAD(6u, 3u, 1u, 1u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, db + 4u));
        TTI_SFPLOAD(2u, 3u, 0u, 140u);
        TTI_SFPMAD(2u, 1u, 0u, 0u, 0u);

        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 6u));
        TTI_SFPMAD(7u, 3u, 1u, 1u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, db + 6u));
        TTI_SFPLOAD(2u, 3u, 0u, 142u);
        TTI_SFPMAD(2u, 1u, 0u, 0u, 0u);

        const uint32_t pb = 144u + (v >> 1) * 4u + (v & 1u) * 2u;
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, pb));
    }
    gdn_sfpu_reduce16_to_dst144();
    gdn_sfpu_pack_dst_blocks(144u, 4u, red_l1);
    FENCE();

    float sq = 0.0f;
    for (uint32_t g = 0u; g < 4u; ++g) {
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t v = g * 4u + r;
            const float ov = red_f[g * 64u + r * 16u];
            o_row[v] = ov;
            sq += ov * ov;
        }
    }
    return sq;
}

static inline void gdn_sfpu_unpack_state(uint32_t state_l1) {
    set_base_cfg(L1Base::Unpack0, state_l1);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
    FENCE();
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, 32u * 64u - 1u));
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
    tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, 0u));
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
}

static inline void gdn_sfpu_pack_state(uint32_t state_l1) {
    gdn_sfpu_pack_dst_blocks(0u, 32u, state_l1);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

} // namespace q38fw
