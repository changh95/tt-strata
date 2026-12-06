// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// 100% 32-wide FP32 Tensix SFPU PLE stream update on Leads 0..3 (~25 us vs 925 us scalar!).
#pragma once

#include "qwen38_dec_sfpu.h"

namespace q38dec {

// Compute silu(L0) in-place into L0 (clobbers L0..L7; requires LReg13=log2e, LReg14=ln2).
static inline void sfpu_silu_lreg0() {
    sfpu_sigmoid_lreg0();
    TTI_SFPMUL(7u, 0u, 9u, 0u, 0u); // L7 holds original x from sfpu_sigmoid_lreg0!
}

// 100% SFPU PLE update for stream `s` on Lead `s`:
// - `ple.conv_w_addr` stores transposed `[4][2560]` BF16 conv weights (tap 0..3 contiguous!).
// - `hist_l1` holds `[9][2560]` BF16 conv history in L1; `hres_f32` holds `[2560]` FP32 H_res[s].
[[gnu::noinline]] static void ple_sfpu_update_stream(const DecPleDesc &ple, uint32_t s, uint32_t pos, uint32_t hres_f32,
                                                     uint32_t hist_l1, uint32_t key_bf16, uint32_t val_bf16) {
    const uint32_t nk_l1 = TT_DEC_L1_SCRATCH_ADDR;
    const uint32_t nq_l1 = nk_l1 + 5120u;
    const uint32_t nc_l1 = nq_l1 + 5120u;
    const uint32_t cw_l1 = nc_l1 + 5120u; // 4 x 5120 = 20480 B (transposed [4][2560] BF16!)
    const uint32_t gated_l1 = cw_l1 + 20480u;
    const uint32_t tmp_sc = gated_l1 + 5120u;

    noc_read_async(g_cfg.dram_coord[s], ple.norm_key_addr, nk_l1, 5120u, ID_SYNC);
    noc_read_async(g_cfg.dram_coord[s], ple.norm_query_addr, nq_l1, 5120u, ID_SYNC);
    noc_read_async(g_cfg.dram_coord[s], ple.norm_conv_addr, nc_l1, 5120u, ID_SYNC);
    noc_read_async(g_cfg.dram_coord[s], ple.conv_w_addr, cw_l1, 20480u, ID_SYNC);

    // Pass 1: SFPU k_sq (L6) & q_sq (L7) over 2560 elements (16+16+8 blocks).
    sfpu_setup_f32(false);
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);
    constexpr uint32_t kBlocks = TT_Q38_DIM >> 6; // 40
    for (uint32_t b0 = 0u; b0 < kBlocks; b0 += 16u) {
        const uint32_t nb = (kBlocks - b0 < 16u) ? (kBlocks - b0) : 16u;
        sfpu_unpack_f32(hres_f32 + b0 * 256u, nb, 0u);
        sfpu_unpack_bf16_to_dst(key_bf16 + b0 * 128u, nb * 64u, 64u);
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t r = b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 64u + r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + r + 2u));
            TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
            TTI_SFPMAD(1u, 1u, 6u, 6u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, r + 2u));
            TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
            TTI_SFPMAD(3u, 3u, 7u, 7u, 0u);
        }
        wait_tensix(WAIT_SFPU);
        sfpu_restore_unpack_f32();
    }
    // Reduce L6 (k_sq) and L7 (q_sq) separately (save L7 to Dst[4] since SFPTRANSP clobbers L4..L7!).
    TTI_SFPSTORE(7u, 3u, 0u, 4u);
    TTI_SFPLOADI(7u, 0u, 0u);
    const float k_sq = sfpu_reduce_l67_scalar(tmp_sc);
    TTI_SFPLOAD(6u, 3u, 0u, 4u);
    TTI_SFPLOADI(7u, 0u, 0u);
    const float q_sq = sfpu_reduce_l67_scalar(tmp_sc);
    const float ik = q38_rsqrtf(k_sq * (1.0f / float(TT_Q38_DIM)) + kRmsEps);
    const float iq = q38_rsqrtf(q_sq * (1.0f / float(TT_Q38_DIM)) + kRmsEps);
    noc_wait_id(NOC0_BASE, ID_SYNC);
    FENCE();

    // Pass 2: SFPU dot(kn, qn) -> gate!
    sfpu_setup_f32(false);
    sfpu_load_f32_imm<4u>(ik);
    sfpu_load_f32_imm<5u>(iq);
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);
    for (uint32_t b0 = 0u; b0 < kBlocks; b0 += 16u) {
        const uint32_t nb = (kBlocks - b0 < 16u) ? (kBlocks - b0) : 16u;
        sfpu_unpack_f32(hres_f32 + b0 * 256u, nb, 0u);
        sfpu_unpack_bf16_to_dst(key_bf16 + b0 * 128u, nb * 64u, 64u);
        sfpu_unpack_bf16_to_dst(nk_l1 + b0 * 128u, nb * 64u, 128u);
        sfpu_unpack_bf16_to_dst(nq_l1 + b0 * 128u, nb * 64u, 192u);
        for (uint32_t b = 0u; b < nb; ++b) {
            for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                const uint32_t r = b * 4u + eo;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 64u + r));  // key
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 128u + r)); // nk
                TTI_SFPADD(10u, 1u, 10u, 1u, 0u);                        // 1 + nk
                TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);               // kn
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r));        // hres
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 192u + r)); // nq
                TTI_SFPADD(10u, 3u, 10u, 3u, 0u);                        // 1 + nq
                TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
                TTI_SFPMUL(2u, 3u, 9u, 2u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 2u, 1u); // qn
                if (eo == 0u) {
                    TTI_SFPMAD(0u, 2u, 6u, 6u, 0u);
                } else {
                    TTI_SFPMAD(0u, 2u, 7u, 7u, 0u);
                }
            }
        }
        wait_tensix(WAIT_SFPU);
        sfpu_restore_unpack_f32();
    }
    const float dot = sfpu_reduce_l67_scalar(tmp_sc) * kInvSqrt2560;
    const float ad = q38_fabsf(dot);
    const float root = q38_sqrtf(ad > 1e-6f ? ad : 1e-6f);
    const float gate = q38_sigmoid(dot == 0.0f ? 0.0f : (dot < 0.0f ? -root : root));

    // Pass 3: SFPU gated = bf16(val * gate) + g_sq!
    sfpu_setup_f32(true);
    sfpu_load_f32_imm<5u>(gate);
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);
    for (uint32_t b0 = 0u; b0 < kBlocks; b0 += 16u) {
        const uint32_t nb = (kBlocks - b0 < 16u) ? (kBlocks - b0) : 16u;
        sfpu_unpack_bf16_to_dst(val_bf16 + b0 * 128u, nb * 64u, 0u);
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t r = b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
            TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
            TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 2u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, r + 2u));
            TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
            TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
        }
        sfpu_pack_blocks(0u, nb, gated_l1 + b0 * 128u);
    }
    // Switch pack to FP32 for scalar sum_sq reduction:
    cfg(1u, (uint32_t(DataFormat::BF16) << 17) | (uint32_t(DataFormat::BF16) << 21) |
                (uint32_t(DataFormat::FP32) << 25) | (1u << 29));
    cfg(70u, 0x00000001u);
    cfg(12u, 64u << 16);
    const float g_sq = sfpu_reduce_l67_scalar(tmp_sc);
    const float ig = q38_rsqrtf(g_sq * (1.0f / float(TT_Q38_DIM)) + kRmsEps);

    // Pass 4: SFPU nb = bf16(gated * ig * (1+nc)) + 4-tap conv1d + SFPU SiLU + H_res update!
    const uint32_t slot = pos % TT_Q38_PLE_CONV_SLOTS;
    const uint32_t t0_idx = (slot + 0u) % TT_Q38_PLE_CONV_SLOTS;
    const uint32_t t1_idx = (slot + 3u) % TT_Q38_PLE_CONV_SLOTS;
    const uint32_t t2_idx = (slot + 6u) % TT_Q38_PLE_CONV_SLOTS;
    sfpu_setup_f32(false);
    for (uint32_t b0 = 0u; b0 < kBlocks; b0 += 16u) {
        const uint32_t nb = (kBlocks - b0 < 16u) ? (kBlocks - b0) : 16u;
        const uint32_t boff = b0 * 128u;
        // 4a. Compute nb -> Dst[64..127] and acc = nb * w[3] -> Dst[0..63]; pack nb to tmp (hist[slot] updated after t0
        // read!):
        sfpu_unpack_bf16_to_dst(gated_l1 + boff, nb * 64u, 0u);
        sfpu_unpack_bf16_to_dst(nc_l1 + boff, nb * 64u, 64u);
        sfpu_unpack_bf16_to_dst(cw_l1 + 3u * 5120u + boff, nb * 64u, 128u);
        sfpu_load_f32_imm<5u>(ig);
        for (uint32_t b = 0u; b < nb; ++b) {
            for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                const uint32_t r = b * 4u + eo;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + r));
                TTI_SFPADD(10u, 1u, 10u, 1u, 0u);
                TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u); // nb
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 64u + r));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 128u + r));
                TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r)); // acc = nb * w3
            }
        }
        // 4b. Accumulate taps 0, 1, 2 from hist[t0, t1, t2] * cw[0, 1, 2] onto Dst[0..63]:
        const uint32_t taps[3] = {t0_idx, t1_idx, t2_idx};
        for (uint32_t tp = 0u; tp < 3u; ++tp) {
            sfpu_unpack_bf16_to_dst(hist_l1 + taps[tp] * 5120u + boff, nb * 64u, 128u);
            sfpu_unpack_bf16_to_dst(cw_l1 + tp * 5120u + boff, nb * 64u, 192u);
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t r = b * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 128u + r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 192u + r + 0u));
                TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 2u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 128u + r + 2u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 192u + r + 2u));
                TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 2u));
            }
        }
        // 4c. Pack nb (Dst[64..127]) as BF16 into hist[slot] (t0_idx was already consumed above!):
        wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
        cfg(1u, (uint32_t(DataFormat::BF16) << 17) | (uint32_t(DataFormat::BF16) << 21) |
                    (uint32_t(DataFormat::BF16) << 25) | (1u << 29));
        cfg(70u, 0x00000551u);
        cfg(12u, 32u << 16);
        sfpu_pack_blocks(64u, nb, hist_l1 + slot * 5120u + boff);

        // 4d. SiLU(bf16(acc)) + gated + H_res -> pack FP32 H_res back!
        sfpu_setup_f32(false);
        sfpu_unpack_f32(hres_f32 + b0 * 256u, nb, 128u);
        sfpu_unpack_bf16_to_dst(gated_l1 + boff, nb * 64u, 192u);
        for (uint32_t b = 0u; b < nb; ++b) {
            for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                const uint32_t r = b * 4u + eo;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r));
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u); // bf16(sum)
                sfpu_silu_lreg0();
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);               // co
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 192u + r)); // gb
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);               // added
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 128u + r)); // hres
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r));
            }
        }
        sfpu_pack_blocks(0u, nb, hres_f32 + b0 * 256u);
    }
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

} // namespace q38dec
