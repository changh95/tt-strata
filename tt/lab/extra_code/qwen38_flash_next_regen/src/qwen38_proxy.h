// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Bit-exact Blackhole Tensix FPU MVMUL + SFPU fold proxy for BFP4-LoFi, BFP8-HiFi2, and BF16-HiFi2,
// plus tiled BF16/FP32 pack/unpack helpers matching `brisc_qwen38.cpp` bit-for-bit.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "qwen38_fw.h"
#include "qwen38_math.h"
#include "tt_matvec.h"

namespace q38proxy {

inline uint32_t flush_denorm_f32(uint32_t u) {
    return ((u & 0x7F800000u) == 0u) ? (u & 0x80000000u) : u;
}

inline uint32_t sfpu_add_f32(uint32_t a, uint32_t b) {
    a = flush_denorm_f32(a);
    b = flush_denorm_f32(b);
    const float res = std::bit_cast<float>(a) + std::bit_cast<float>(b);
    return flush_denorm_f32(std::bit_cast<uint32_t>(res));
}

// Blackhole Tensix Packer FP32 -> BF16 conversion (matches PACR round-half-up + denorm flush).
inline uint16_t pack_f32_to_bf16_bh(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        u = (u & 0x80000000u) | 0x7F800000u;
    }
    u = (u + 0x8000u) >> 16;
    if ((u & 0x7FFFu) < 0x80u) {
        u &= 0x8000u;
    }
    return uint16_t(u);
}

inline uint32_t align_man_scalar(uint32_t man, uint32_t sign, int32_t exp_val, int32_t exp) {
    if (exp_val >= exp) {
        return man;
    }
    const uint32_t diff = uint32_t(exp - exp_val);
    if (diff >= 31u) {
        return 0u;
    }
    return (man + (1u << (diff - 1u)) - sign) >> diff;
}

inline uint32_t norm_enc_fp32_acc(uint32_t s0, int32_t e0, uint32_t m0, uint32_t s1, int32_t e1, uint32_t m1,
                                  uint32_t dst_val) {
    const uint32_t sign_dst = dst_val >> 31;
    const int32_t exp_dst = int32_t((dst_val >> 23) & 255u);
    uint32_t man_dst = exp_dst ? ((dst_val & 0x7FFFFFu) | 0x800000u) : 0u;
    int32_t exp = std::max(std::max(e0, e1), exp_dst);
    m0 = align_man_scalar(m0, s0, e0, exp);
    m1 = align_man_scalar(m1, s1, e1, exp);
    man_dst = align_man_scalar(man_dst, 0u, exp_dst, exp);

    uint32_t sign = sign_dst;
    int32_t man = int32_t(man_dst);
    man += (s0 == sign) ? int32_t(m0) : -int32_t(m0);
    man += (s1 == sign) ? int32_t(m1) : -int32_t(m1);
    if (man < 0) {
        man = -man;
        sign ^= 1u;
    }
    if (man == 0 || exp <= 0) {
        return 0u;
    }
    uint32_t mu = uint32_t(man);
    const int32_t shift = int32_t(std::countl_zero(mu)) - 8;
    exp -= shift;
    if (shift < 0) {
        const uint32_t rs = uint32_t(-shift);
        mu = (mu + (1u << (rs - 1u))) >> rs;
    } else {
        mu <<= uint32_t(shift);
    }
    if (mu & 0x1000000u) {
        ++exp;
    }
    mu &= 0x7FFFFFu;
    if (exp <= 0) {
        return 0u;
    }
    if (exp >= 255) {
        return (sign << 31) | (255u << 23);
    }
    return (sign << 31) | (uint32_t(exp) << 23) | mu;
}

inline uint32_t bfp8_byte_to_srca(uint8_t packed, uint8_t shared_exp) {
    const uint32_t sign = uint32_t(packed) >> 7;
    const uint32_t mag = (uint32_t(packed) << 1) & 255u;
    if (mag == 0u) {
        return (sign * 0xFF80u) << 3;
    }
    const uint32_t lz = uint32_t(std::countl_zero(mag)) - 24u;
    const uint32_t exp = (uint32_t(shared_exp) - lz) & 255u;
    const uint32_t bf16 = (sign << 15) | (exp << 7) | ((mag << lz) & 0x7Eu);
    return bf16 << 3;
}

inline uint32_t bfp4_nib_to_srca(uint8_t nib, uint8_t shared_exp) {
    const uint32_t sign = (uint32_t(nib) >> 3) & 1u;
    const uint32_t mag = (uint32_t(nib) & 7u) << 5; // align 3-bit mag into top of 8-bit field
    if (mag == 0u) {
        return (sign * 0xFF80u) << 3;
    }
    const uint32_t lz = uint32_t(std::countl_zero(mag)) - 24u;
    const uint32_t exp = (uint32_t(shared_exp) - lz) & 255u;
    const uint32_t bf16 = (sign << 15) | (exp << 7) | ((mag << lz) & 0x7Eu);
    return bf16 << 3;
}

// Compute one 16-output-row tile (phase 0 or 1) against 16 BF16 B values (shifted << 3 into SrcB encoding).
template<uint32_t Phase>
inline void mvmul_tile_16_srca(const uint32_t srca[16][16], const uint32_t b_vals[16], uint32_t dst_enc[16]) {
    constexpr int32_t exp_adj = -127 - (Phase ? 5 : 0);
    for (uint32_t n = 0u; n < 16u; ++n) {
        uint32_t s_sop[2]{};
        int32_t e_sop[2]{};
        uint32_t m_sop[2]{};
        for (uint32_t half = 0u; half < 2u; ++half) {
            uint32_t signs[8];
            int32_t exps[8];
            uint32_t mans[8];
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t k = half * 8u + i;
                const uint32_t a = srca[k][n];
                const uint32_t b = b_vals[k];
                const bool zero = ((a & 0x3FFFFu) < 0x400u) || ((b & 0x3FFFFu) < 0x400u);
                if (zero) {
                    signs[i] = 0u;
                    exps[i] = 0;
                    mans[i] = 0u;
                } else {
                    const uint32_t ea = (a >> 10) & 255u;
                    const uint32_t eb = (b >> 10) & 255u;
                    uint32_t ma = (a & 0x3FFu) | 0x400u;
                    uint32_t mb = (b & 0x3FFu) | 0x400u;
                    ma = Phase ? ((ma >> 1) & 31u) : (ma >> 6);
                    mb >>= 4;
                    signs[i] = ((a >> 18) ^ (b >> 18)) & 1u;
                    exps[i] = int32_t(ea + eb) + exp_adj;
                    mans[i] = ma * mb;
                }
            }
            int32_t emax = exps[0];
            for (uint32_t i = 1u; i < 8u; ++i) {
                emax = std::max(emax, exps[i]);
            }
            int32_t acc = 0;
            if (emax > 0) {
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t ed = std::min(uint32_t(emax - exps[i]), 30u);
                    const uint32_t m = ((mans[i] << 1) + (1u << ed)) >> (ed + 1u);
                    acc += signs[i] ? -int32_t(m) : int32_t(m);
                }
            }
            s_sop[half] = (acc < 0) ? 1u : 0u;
            m_sop[half] = uint32_t(acc < 0 ? -acc : acc) << 13;
            e_sop[half] = (emax > 0) ? emax : 0;
        }
        const uint32_t dv = dst_decode_fp32_proxy(dst_enc[n]);
        const uint32_t res = norm_enc_fp32_acc(s_sop[0], e_sop[0], m_sop[0], s_sop[1], e_sop[1], m_sop[1], dv);
        dst_enc[n] = dst_encode_fp32_proxy(res);
    }
}

// Bit-exact Blackhole Tensix MVMUL of ONE 16-row strip (BFP4-LoFi, BFP8-HiFi2, or BF16-HiFi2) against `x_bf16[rows x
// K]`. Produces `out_f32[rows x 16]` matching `mvmul_one_strip` + `sfpu_fold_8rows` bit-for-bit!
inline void proxy_mvmul_strip(const uint8_t *strip, uint32_t cols, uint32_t wfmt, const uint16_t *x_bf16, uint32_t rows,
                              float *out_f32, bool bfp8_lofi = false) {
    const uint32_t k_tiles = cols / 16u;
    const uint32_t tile_bytes = (wfmt == TT_Q38_WFMT_BFP4) ? 144u : (wfmt == TT_Q38_WFMT_BFP8 ? 272u : 512u);
    const bool hifi2 = (wfmt == TT_Q38_WFMT_BF16) || (wfmt == TT_Q38_WFMT_BFP8 && !bfp8_lofi);

    uint32_t chains[8][2][16]{};
    uint32_t srca[4][16][16]{};

    for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
        const uint32_t ct = std::min(128u, k_tiles - first_t);
        const uint8_t *chunk = strip + size_t(first_t) * tile_bytes;
        const uint8_t *exps = chunk;
        const uint8_t *data = chunk + size_t(ct) * 16u;

        for (uint32_t base = 0u; base < ct;) {
            const uint32_t grp = (ct - base >= 4u) ? 4u : (ct - base);
            for (uint32_t g = 0u; g < grp; ++g) {
                const uint32_t lt = base + g;
                if (wfmt == TT_Q38_WFMT_BFP4) {
                    const uint8_t *ep = exps + lt * 16u;
                    const uint8_t *dp = data + lt * 128u;
                    for (uint32_t n = 0u; n < 16u; ++n) {
                        for (uint32_t k = 0u; k < 16u; ++k) {
                            const uint8_t b = dp[n * 8u + (k >> 1)];
                            const uint8_t nib = (k & 1u) ? (b >> 4) : (b & 0xFu);
                            srca[g][k][n] = bfp4_nib_to_srca(nib, ep[n]);
                        }
                    }
                } else if (wfmt == TT_Q38_WFMT_BFP8) {
                    const uint8_t *ep = exps + lt * 16u;
                    const uint8_t *dp = data + lt * 256u;
                    for (uint32_t n = 0u; n < 16u; ++n) {
                        for (uint32_t k = 0u; k < 16u; ++k) {
                            srca[g][k][n] = bfp8_byte_to_srca(dp[n * 16u + k], ep[n]);
                        }
                    }
                } else {
                    const auto *tp = (const uint16_t *)(chunk + lt * 512u);
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint16_t *src = tp + (k / 2u) * 32u + (k & 1u) * 16u;
                        for (uint32_t n = 0u; n < 16u; ++n) {
                            srca[g][k][n] = uint32_t(src[n]) << 3;
                        }
                    }
                }
            }
            for (uint32_t r = 0u; r < rows; ++r) {
                uint32_t b_vals[4][16];
                for (uint32_t g = 0u; g < grp; ++g) {
                    const uint32_t kt = first_t + base + g;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        b_vals[g][k] = uint32_t(x_bf16[size_t(r) * cols + kt * 16u + k]) << 3;
                    }
                }
                for (uint32_t g = 0u; g < grp; ++g) {
                    mvmul_tile_16_srca<0u>(srca[g], b_vals[g], chains[r][g & 1u]);
                }
                if (hifi2) {
                    for (uint32_t g = 0u; g < grp; ++g) {
                        mvmul_tile_16_srca<1u>(srca[g], b_vals[g], chains[r][g & 1u]);
                    }
                }
            }
            base += grp;
        }
    }

    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t n = 0u; n < 16u; ++n) {
            const uint32_t c0 = dst_decode_fp32_proxy(chains[r][0][n]);
            const uint32_t c1 = dst_decode_fp32_proxy(chains[r][1][n]);
            out_f32[r * 16u + n] = std::bit_cast<float>(sfpu_add_f32(c0, c1));
        }
    }
}

inline void proxy_matmul(const uint8_t *strips, uint32_t total_strips, uint32_t cols, uint32_t wfmt,
                         const uint16_t *x_bf16, uint32_t rows, std::vector<float> &out_f32) {
    const uint32_t n = total_strips * 16u;
    const uint32_t sb =
        (wfmt == TT_Q38_WFMT_BFP4) ? (cols * 9u) : (wfmt == TT_Q38_WFMT_BFP8 ? (cols * 17u) : (cols * 32u));
    out_f32.assign(size_t(rows) * n, 0.0f);
    float tmp[8 * 16];
    for (uint32_t s = 0u; s < total_strips; ++s) {
        proxy_mvmul_strip(strips + size_t(s) * sb, cols, wfmt, x_bf16, rows, tmp);
        for (uint32_t r = 0u; r < rows; ++r) {
            std::memcpy(out_f32.data() + size_t(r) * n + s * 16u, tmp + r * 16u, 16u * sizeof(float));
        }
    }
}

// Pack [rows x cols] BF16 into firmware layout: flat [cols] when rows==1, tiled [cols/16][8 x 16] when rows>1.
inline void pack_tiled_bf16(const uint16_t *src, uint32_t rows, uint32_t cols, std::vector<uint16_t> &dst) {
    if (rows == 1u) {
        dst.assign(src, src + cols);
        return;
    }
    const uint32_t strips = cols / 16u;
    dst.assign(size_t(strips) * 128u, 0u);
    for (uint32_t s = 0u; s < strips; ++s) {
        for (uint32_t r = 0u; r < rows; ++r) {
            std::memcpy(dst.data() + (size_t(s) * 8u + r) * 16u, src + size_t(r) * cols + s * 16u,
                        16u * sizeof(uint16_t));
        }
    }
}

inline void unpack_tiled_bf16(const uint16_t *src, uint32_t rows, uint32_t cols, std::vector<uint16_t> &dst) {
    if (rows == 1u) {
        dst.assign(src, src + cols);
        return;
    }
    const uint32_t strips = cols / 16u;
    dst.assign(size_t(rows) * cols, 0u);
    for (uint32_t s = 0u; s < strips; ++s) {
        for (uint32_t r = 0u; r < rows; ++r) {
            std::memcpy(dst.data() + size_t(r) * cols + s * 16u, src + (size_t(s) * 8u + r) * 16u,
                        16u * sizeof(uint16_t));
        }
    }
}

inline void unpack_tiled_f32(const float *src, uint32_t rows, uint32_t cols, std::vector<float> &dst) {
    if (rows == 1u) {
        dst.assign(src, src + cols);
        return;
    }
    const uint32_t strips = cols / 16u;
    dst.assign(size_t(rows) * cols, 0.0f);
    for (uint32_t s = 0u; s < strips; ++s) {
        for (uint32_t r = 0u; r < rows; ++r) {
            std::memcpy(dst.data() + size_t(r) * cols + s * 16u, src + (size_t(s) * 8u + r) * 16u, 16u * sizeof(float));
        }
    }
}

} // namespace q38proxy
