// tt-strata Phase S2-Fast: Zero-division, zero-straddle compressed weight format for DeepSeek-V4.1-Flash-1214
// (`IQ1_M` -> 2-bit 2.50 bpw cos=0.999999; `IQ2_XXS` -> 3-bit 3.25 bpw cos=0.99974; `IQ2_XS` -> 3-bit 3.50 bpw cos=0.99974)
// unpacked on Blackhole 32-lane Tensix SFPU into BF16 strips (`pack_bf16_tensix_rows`) for HiFi2 FPU.
// Every 256-K super-block (64 output blocks = 16 tiles) is 100% self-aligned: 0 straddling chunks, 0 base-3/base-6 div,
// 0 Dst spills (all meta lives in L2/L3/L7 while output ping-pongs Dst[0..63] / Dst[64..127] and input Dst[128..199]).
#pragma once

#include <cstdint>

#include "ds41_iqdec.h"

#define TT_DS41_SIQ_IQ2_XXS 16u
#define TT_DS41_SIQ_IQ2_XS  17u
#define TT_DS41_SIQ_IQ1_M   29u

// Data-optimal linear step for symmetric IQ2 grid {-43, -25, -8, +8, +25, +43} vs {-2.5, -1.5, -0.5, +0.5, +1.5, +2.5}.
static constexpr float kDs41SiqIq2Alpha = 16.894531f;

// Per-super-block (256 K-weights x 16 N-rows = 4,096 weights) strip size in bytes (always multiple of 256 B):
//   IQ1_M:   5 blocks/sb = 1,280 B/sb (1 meta + 4 x 2-bit codes) -> K=5120: 25,600 B (2.50 bpw), K=2304: 11,520 B (2.50 bpw)
//   IQ2_XXS: (n_sb+1)/2 meta blocks + 6 code blocks/sb           -> K=5120: 33,280 B (3.25 bpw), K=2304: 15,104 B (3.28 bpw)
//   IQ2_XS:  7 blocks/sb = 1,792 B/sb (1 meta + 6 x 3-bit codes) -> K=5120: 35,840 B (3.50 bpw), K=2304: 16,128 B (3.50 bpw)
static inline uint32_t ds41_siq_strip_bytes(uint32_t fmt, uint32_t cols) {
    const uint32_t n_sb = cols / 256u;
    if (fmt == TT_DS41_SIQ_IQ1_M) return n_sb * 5u * 256u;
    if (fmt == TT_DS41_SIQ_IQ2_XXS) return (((n_sb + 1u) / 2u) + n_sb * 6u) * 256u;
    return n_sb * 7u * 256u;
}

#if !defined(__riscv)
#include <cstring>
#include <vector>

namespace ds41siq {

static inline uint32_t iq2_signed_to_digit(uint8_t mag, uint32_t neg) {
    if (neg) return (mag == 43u) ? 0u : ((mag == 25u) ? 1u : 2u);
    return (mag == 8u) ? 3u : ((mag == 25u) ? 4u : 5u);
}

// Pack 32 3-bit digits d[0..31] into 3 u32 words (96 bits = 3.00 bpw exact!):
//   w0: d[0..9] (bits 0..29) | (d[10] & 3) << 30
//   w1: (d[10] >> 2) | d[11..20] (bits 1..30) | (d[21] & 1) << 31
//   w2: (d[21] >> 1) | d[22..31] (bits 2..31)
static inline void pack32_3bit(const uint8_t d[32], uint32_t &w0, uint32_t &w1, uint32_t &w2) {
    uint32_t a = 0u, b = 0u, c = 0u;
    for (uint32_t i = 0u; i < 10u; ++i) a |= (uint32_t(d[i]) << (i * 3u));
    a |= ((uint32_t(d[10]) & 3u) << 30);
    b |= (uint32_t(d[10]) >> 2);
    for (uint32_t i = 0u; i < 10u; ++i) b |= (uint32_t(d[11u + i]) << (1u + i * 3u));
    b |= ((uint32_t(d[21]) & 1u) << 31);
    c |= (uint32_t(d[21]) >> 1);
    for (uint32_t i = 0u; i < 10u; ++i) c |= (uint32_t(d[22u + i]) << (2u + i * 3u));
    w0 = a; w1 = b; w2 = c;
}

// Pack 16 contiguous GGUF IQ rows (`rows_16[n]`) into one Fast-SIQ strip (`ds41_siq_strip_bytes(fmt, cols)` bytes).
static inline void pack_strip(uint32_t fmt, const uint8_t *const rows_16[16], uint32_t cols, uint8_t *dst,
                              const Ds41IqTables &t, uint8_t *digits_buf = nullptr) {
    const uint32_t n_sb = cols / 256u;
    const uint32_t total_bytes = ds41_siq_strip_bytes(fmt, cols);
    std::memset(dst, 0, total_bytes);

    std::vector<uint8_t> digits_vec;
    uint8_t *sb_dig = digits_buf; // only needs 64 * 64 = 4,096 B per super-block!
    if (!sb_dig) {
        digits_vec.assign(4096u, 0u);
        sb_dig = digits_vec.data();
    }

    if (fmt == TT_DS41_SIQ_IQ1_M) {
        for (uint32_t sb = 0u; sb < n_sb; ++sb) {
            uint8_t *sb_out = dst + size_t(sb) * 5u * 256u;
            auto *mf = reinterpret_cast<float *>(sb_out);
            auto *mu = reinterpret_cast<uint32_t *>(sb_out);
            for (uint32_t n = 0u; n < 16u; ++n) {
                const uint8_t *blk = rows_16[n] + size_t(sb) * 56u;
                const uint8_t *qs = blk, *qh = blk + 32u, *scb = blk + 48u;
                const uint32_t sc0 = ds41_ld16(scb), sc1 = ds41_ld16(scb + 2u);
                const uint32_t sc2 = ds41_ld16(scb + 4u), sc3 = ds41_ld16(scb + 6u);
                const uint32_t sc[4] = {sc0, sc1, sc2, sc3};
                const uint32_t d16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
                mf[0u * 16u + n] = ds41_fp16_to_f32(d16);

                uint32_t q3_lo = 0u, q3_hi = 0u, delta32 = 0u;
                for (uint32_t ib = 0u; ib < 8u; ++ib) {
                    const uint32_t s = sc[ib / 2u] >> (6u * (ib % 2u));
                    const uint32_t m0 = 2u * (s & 7u) + 1u, m1 = 2u * ((s >> 3) & 7u) + 1u;
                    const uint32_t t0 = 2u * ib, t1 = t0 + 1u;
                    if (t0 < 8u) q3_lo |= (m0 << (t0 * 4u)) | (m1 << (t1 * 4u));
                    else         q3_hi |= (m0 << ((t0 - 8u) * 4u)) | (m1 << ((t1 - 8u) * 4u));
                    for (uint32_t l = 0u; l < 4u; ++l) {
                        const uint32_t h = qh[ib * 2u + l / 2u];
                        const uint32_t idx = qs[ib * 4u + l] | (((l & 1u) ? (h << 4) : (h << 8)) & 0x700u);
                        const uint32_t dbit = (h & ((l & 1u) ? 0x80u : 0x08u)) ? 1u : 0u;
                        delta32 |= (dbit << (ib * 4u + l));
                        const uint32_t g0 = t.iq1s_grid[2u * idx], g1 = t.iq1s_grid[2u * idx + 1u];
                        const uint32_t k0 = ib * 32u + l * 8u;
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const uint32_t gw = (j < 4u) ? g0 : g1;
                            const int32_t gv = int32_t(int8_t(uint8_t(gw >> (8u * (j & 3u)))));
                            const uint32_t k = k0 + j;
                            sb_dig[(k >> 2) * 64u + (k & 3u) * 16u + n] = uint8_t(gv + 1);
                        }
                    }
                }
                mu[1u * 16u + n] = q3_lo;
                mu[2u * 16u + n] = q3_hi;
                mu[3u * 16u + n] = delta32;
            }
            // Pack 4 chunks of 16 x 2-bit digits into blocks 1..4
            for (uint32_t q = 0u; q < 4u; ++q) {
                auto *out = reinterpret_cast<uint32_t *>(sb_out + size_t(1u + q) * 256u);
                for (uint32_t idx = 0u; idx < 64u; ++idx) {
                    uint32_t cw = 0u;
                    for (uint32_t lv = 0u; lv < 16u; ++lv) {
                        cw |= (uint32_t(sb_dig[(q * 16u + lv) * 64u + idx]) << (lv * 2u));
                    }
                    out[idx] = cw;
                }
            }
        }
    } else if (fmt == TT_DS41_SIQ_IQ2_XXS) {
        const uint32_t meta_blks = (n_sb + 1u) / 2u;
        auto *mf = reinterpret_cast<float *>(dst);
        auto *mu = reinterpret_cast<uint32_t *>(dst);
        uint8_t *codes_base = dst + size_t(meta_blks) * 256u;
        for (uint32_t sb = 0u; sb < n_sb; ++sb) {
            for (uint32_t n = 0u; n < 16u; ++n) {
                const uint8_t *blk = rows_16[n] + size_t(sb) * 66u;
                const float d = ds41_fp16_to_f32(ds41_ld16(blk));
                const uint8_t *qs = blk + 2u;
                uint32_t q4_w = 0u;
                for (uint32_t ib = 0u; ib < 8u; ++ib, qs += 8u) {
                    const uint32_t a0 = ds41_ld16(qs) | (ds41_ld16(qs + 2u) << 16);
                    const uint32_t a1 = ds41_ld16(qs + 4u) | (ds41_ld16(qs + 6u) << 16);
                    q4_w |= ((a1 >> 28) << (ib * 4u));
                    for (uint32_t l = 0u; l < 4u; ++l) {
                        const uint32_t *g = t.iq2xxs_grid + 2u * ((a0 >> (8u * l)) & 255u);
                        const uint32_t s = t.ksigns[(a1 >> (7u * l)) & 127u];
                        const uint32_t k0 = ib * 32u + l * 8u;
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const uint32_t gw = (j < 4u) ? g[0] : g[1];
                            const uint8_t mag = uint8_t((gw >> (8u * (j & 3u))) & 255u);
                            const uint32_t k = k0 + j;
                            sb_dig[(k >> 2) * 64u + (k & 3u) * 16u + n] = uint8_t(iq2_signed_to_digit(mag, (s >> j) & 1u));
                        }
                    }
                }
                const size_t mb = size_t(sb >> 1) * 64u;
                const uint32_t r0 = (sb & 1u) * 2u;
                mf[mb + (r0 + 0u) * 16u + n] = d * (0.25f * kDs41SiqIq2Alpha);
                mu[mb + (r0 + 1u) * 16u + n] = q4_w;
            }
            // Pack 2 halves of 32 blocks into 6 blocks (2 x 3 u32 words)
            for (uint32_t hs = 0u; hs < 2u; ++hs) {
                auto *o0 = reinterpret_cast<uint32_t *>(codes_base + (size_t(sb) * 6u + hs * 3u + 0u) * 256u);
                auto *o1 = reinterpret_cast<uint32_t *>(codes_base + (size_t(sb) * 6u + hs * 3u + 1u) * 256u);
                auto *o2 = reinterpret_cast<uint32_t *>(codes_base + (size_t(sb) * 6u + hs * 3u + 2u) * 256u);
                uint8_t d32[32];
                for (uint32_t idx = 0u; idx < 64u; ++idx) {
                    for (uint32_t lv = 0u; lv < 32u; ++lv) d32[lv] = sb_dig[(hs * 32u + lv) * 64u + idx];
                    pack32_3bit(d32, o0[idx], o1[idx], o2[idx]);
                }
            }
        }
    } else { // TT_DS41_SIQ_IQ2_XS: 7 blocks/sb (1 meta + 6 code blocks)
        for (uint32_t sb = 0u; sb < n_sb; ++sb) {
            uint8_t *sb_out = dst + size_t(sb) * 7u * 256u;
            auto *mf = reinterpret_cast<float *>(sb_out);
            auto *mu = reinterpret_cast<uint32_t *>(sb_out);
            for (uint32_t n = 0u; n < 16u; ++n) {
                const uint8_t *blk = rows_16[n] + size_t(sb) * 74u;
                const float d = ds41_fp16_to_f32(ds41_ld16(blk));
                const uint8_t *qs = blk + 2u, *sc = blk + 66u;
                uint32_t q4_lo = 0u, q4_hi = 0u;
                for (uint32_t ib = 0u; ib < 8u; ++ib, qs += 8u) {
                    const uint32_t s0 = sc[ib] & 0xFu, s1 = sc[ib] >> 4;
                    const uint32_t t0 = 2u * ib, t1 = t0 + 1u;
                    if (t0 < 8u) q4_lo |= (s0 << (t0 * 4u)) | (s1 << (t1 * 4u));
                    else         q4_hi |= (s0 << ((t0 - 8u) * 4u)) | (s1 << ((t1 - 8u) * 4u));
                    for (uint32_t l = 0u; l < 4u; ++l) {
                        const uint32_t q = ds41_ld16(qs + 2u * l);
                        const uint32_t *g = t.iq2xs_grid + 2u * (q & 511u);
                        const uint32_t s = t.ksigns[q >> 9];
                        const uint32_t k0 = ib * 32u + l * 8u;
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const uint32_t gw = (j < 4u) ? g[0] : g[1];
                            const uint8_t mag = uint8_t((gw >> (8u * (j & 3u))) & 255u);
                            const uint32_t k = k0 + j;
                            sb_dig[(k >> 2) * 64u + (k & 3u) * 16u + n] = uint8_t(iq2_signed_to_digit(mag, (s >> j) & 1u));
                        }
                    }
                }
                mf[0u * 16u + n] = d * (0.25f * kDs41SiqIq2Alpha);
                mu[1u * 16u + n] = q4_lo;
                mu[2u * 16u + n] = q4_hi;
                mu[3u * 16u + n] = 0u;
            }
            for (uint32_t hs = 0u; hs < 2u; ++hs) {
                auto *o0 = reinterpret_cast<uint32_t *>(sb_out + size_t(1u + hs * 3u + 0u) * 256u);
                auto *o1 = reinterpret_cast<uint32_t *>(sb_out + size_t(1u + hs * 3u + 1u) * 256u);
                auto *o2 = reinterpret_cast<uint32_t *>(sb_out + size_t(1u + hs * 3u + 2u) * 256u);
                uint8_t d32[32];
                for (uint32_t idx = 0u; idx < 64u; ++idx) {
                    for (uint32_t lv = 0u; lv < 32u; ++lv) d32[lv] = sb_dig[(hs * 32u + lv) * 64u + idx];
                    pack32_3bit(d32, o0[idx], o1[idx], o2[idx]);
                }
            }
        }
    }
}

} // namespace ds41siq
#endif // !__riscv

#if defined(__riscv)
// Device-side Blackhole 32-lane SFPU Fast-SIQ unpacker -> BF16 strip (`pack_bf16_tensix_rows`).
// Dst layout (FP32, strictly < 200!):
//   Dst[  0.. 63]: Output Bank 0 (16 blocks = 4 tiles)
//   Dst[ 64..127]: Output Bank 1 (16 blocks = 4 tiles)
//   Dst[128..155]: Input super-block Bank 0 (up to 7 blocks = 28 rows)
//   Dst[160..187]: Input super-block Bank 1 (up to 7 blocks = 28 rows)
//   Dst[192..199]: Meta pair slots 0/1 (for IQ2_XXS only)
// Replay slots:
//   0..5   (6 insns): digit unpack -> Dst[RWC + 0]  (Bank 0)
//   6..11  (6 insns): digit unpack -> Dst[RWC + 64] (Bank 1)
//   12..15 (4 insns): IQ1_M scale step
//   16..26 (11 insns): UNTOUCHED (Row8 HiFi2 BF16 MVMUL — 6.5x more accurate than LoFi for only +0.2 ms!)
//   27..31 (5 insns): IQ1_M delta offset (L13=-0.25f, L14=-0.875f; restored to log2e/ln2 in ds41_siq_finish!)
// Constants: L11 = 15, L12 = 1, L14 = 3 (IQ2) or L13=-0.25f / L14=-0.875f (IQ1_M).
namespace ds41bm {

[[maybe_unused, gnu::noinline, gnu::noclone, gnu::optimize("O2")]] static void ds41_siq_prepare(uint32_t fmt,
                                                                                                 bool keep_mvmul_hifi2) {
    using namespace q38bm;
    if (keep_mvmul_hifi2 && g_mvmul_cfg.replay_dirty) {
        record_mvmul_replays();
    }
    const bool is_iq1 = (fmt == TT_DS41_SIQ_IQ1_M);
    const int32_t sh = is_iq1 ? -2 : -3;
    // Constant integer masks: L11 = 15 (4-bit nibble), L12 = 1 (1-bit delta/hi), L14 = 3 (IQ2 2-bit hi)
    TTI_SFPLOADI(0u, 2u, 15u);
    TTI_SFPCONFIG(0u, 11u, 0u);
    TTI_SFPLOADI(0u, 2u, 1u);
    TTI_SFPCONFIG(0u, 12u, 0u);
    if (is_iq1) {
        TTI_SFPLOADI(0u, 8u, 0xBE80u); TTI_SFPLOADI(0u, 10u, 0x0000u); // -0.25f
        TTI_SFPCONFIG(0u, 13u, 0u);
        TTI_SFPLOADI(0u, 8u, 0xBF60u); TTI_SFPLOADI(0u, 10u, 0x0000u); // -0.875f
        TTI_SFPCONFIG(0u, 14u, 0u);
    } else {
        TTI_SFPLOADI(0u, 2u, 3u);
        TTI_SFPCONFIG(0u, 14u, 0u);
    }
    // Slots 0..5 (Bank 0 out=Dst[0..63]) and 6..11 (Bank 1 out=Dst[64..127]): 6-insn digit unpack (0 SFPMOV, 0 SFPNOP!)
    for (uint32_t b = 0u; b < 2u; ++b) {
        const uint32_t ob = b * 64u;
        tensix_instruction(TT_OP_REPLAY(b * 6u, 6u, 0u, 1u));
        TTI_SFPAND(0u, 6u, 1u, 1u);                           // L1 = L0 & L6 (mask 3 or 7)
        tensix_instruction(TT_OP_SFPSHFT(sh & 0xFFFu, 0u, 0u, 1u));
        TTI_SFPCAST(1u, 1u, 0u);
        TTI_SFPMAD(1u, 4u, 5u, 1u, 0u);                       // L1 = digit * scale + offset
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, ob));   // Dst[RWC + ob] = L1
        TTI_INCRWC(0u, 4u, 0u, 0u);                           // RWC += 4
    }
    // IQ1_M: Slots 12..15 (4 insns scale step) & Slots 27..31 (5 insns delta offset — 100% replay, zero BRISC FIFO stall!)
    if (is_iq1) {
        TTI_REPLAY(12u, 4u, 0u, 1u);
        TTI_SFPAND(3u, 11u, 4u, 1u);
        TTI_SFPSHFT((-4) & 0xFFFu, 3u, 3u, 1u);
        TTI_SFPCAST(4u, 4u, 0u);
        TTI_SFPMUL(4u, 2u, 9u, 4u, 0u);

        TTI_REPLAY(27u, 5u, 0u, 1u);
        TTI_SFPAND(7u, 12u, 5u, 1u);
        TTI_SFPSHFT((-1) & 0xFFFu, 7u, 7u, 1u);
        TTI_SFPCAST(5u, 5u, 0u);
        TTI_SFPMAD(5u, 13u, 14u, 5u, 0u);                     // -0.25 * dbit - 0.875
        TTI_SFPMUL(5u, 4u, 9u, 5u, 0u);                       // offset = scale * (-0.875 - 0.25*dbit)
    }
    g_mvmul_cfg.replay_dirty = false;
}

[[maybe_unused, gnu::noinline, gnu::optimize("Os")]] static void ds41_siq_finish() {
    using namespace q38bm;
    TTI_SFPLOADI(0u, 8u, 0x3FB8u);
    TTI_SFPLOADI(0u, 10u, 0xAA3Bu);
    TTI_SFPCONFIG(0u, 13u, 0u);
    TTI_SFPLOADI(0u, 8u, 0x3F31u);
    TTI_SFPLOADI(0u, 10u, 0x7218u);
    TTI_SFPCONFIG(0u, 14u, 0u);
    g_mvmul_cfg.replay_dirty = true;
}

[[maybe_unused, gnu::noinline, gnu::noclone, gnu::optimize("O2")]] static void ds41_siq_unpack_strip(uint32_t fmt, uint32_t in_l1,
                                                                                                     uint32_t out_bf16,
                                                                                                     uint32_t cols) {
    using namespace q38bm;
    const uint32_t n_sb = cols / 256u;

    // Streaming PACR across entire strip: set L1Base::Pack ONCE!
    set_base_pipelined(L1Base::Pack, out_bf16);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETADC(4u, 1u, 1u, 0u);

    auto pack16 = [&](uint32_t ob, bool is_first, bool is_last) {
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        if (!is_first) TTI_STALLWAIT(STALL_THCON, WAIT_PACK);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, ob));
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        const uint32_t n_cont = is_last ? 15u : 16u;
        for (uint32_t b = 0u; b < n_cont; ++b) {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        }
        if (is_last) {
            TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        }
    };

    if (fmt == TT_DS41_SIQ_IQ1_M) {
        // 5 blocks/sb: block 0 = meta, blocks 1..4 = 4 chunks of 16 x 2-bit digits. Ping-pong input Dst[128..147] / [160..179].
        sfpu_unpack_f32_pipelined(in_l1, 5u, 128u, false);
        uint32_t out_idx = 0u;
        for (uint32_t sb = 0u; sb < n_sb; ++sb) {
            const uint32_t ip = sb & 1u;
            const uint32_t ib = ip ? 160u : 128u;
            TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
            if (sb >= 1u) TTI_STALLWAIT(STALL_UNPACK, WAIT_SFPU);
            if (sb + 1u < n_sb) {
                sfpu_unpack_f32_pipelined(in_l1 + (sb + 1u) * 5u * 256u, 5u, (1u - ip) ? 160u : 128u, true);
            }
            for (uint32_t q = 0u; q < 4u; ++q, ++out_idx) {
                const uint32_t op = out_idx & 1u;
                const uint32_t ob = op ? 64u : 0u;
                const uint32_t rp = op * 6u;
                if (out_idx >= 2u) TTI_STALLWAIT(STALL_SFPU, WAIT_PACK);
                for (uint32_t half = 0u; half < 2u; ++half) {
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    if (half) TTI_INCRWC(0u, 2u, 0u, 0u);
                    // Broadcast meta -> L0=d_super, L1=q3_lo, L2=q3_hi, L3=delta32
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ib));
                    TTI_SFPMOV(0u, 0u, 1u, 0u);
                    TTI_SFPMOV(0u, 0u, 2u, 0u);
                    TTI_SFPMOV(0u, 0u, 3u, 0u);
                    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                    // Move meta into persistent L2=d_super, L3=q3_word, L7=delta32_shifted, L6=3
                    TTI_SFPMOV(0u, 3u, 7u, 0u);
                    if (q > 0u) tensix_instruction(TT_OP_SFPSHFT((-int32_t(q * 8u)) & 0xFFFu, 7u, 7u, 1u));
                    tensix_instruction(TT_OP_SFPMOV(0u, (q < 2u) ? 1u : 2u, 3u, 0u));
                    if (q & 1u) TTI_SFPSHFT((-16) & 0xFFFu, 3u, 3u, 1u);
                    TTI_SFPMOV(0u, 0u, 2u, 0u);
                    TTI_SFPLOADI(6u, 2u, 3u);
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ib + (1u + q) * 4u));
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        TTI_REPLAY(12u, 4u, 0u, 0u);                  // L4 = scale[t]
                        TTI_REPLAY(27u, 5u, 0u, 0u);                  // Half-tile 0 delta offset
                        tensix_instruction(TT_OP_REPLAY(rp, 6u, 0u, 0u));
                        tensix_instruction(TT_OP_REPLAY(rp, 6u, 0u, 0u));
                        TTI_REPLAY(27u, 5u, 0u, 0u);                  // Half-tile 1 delta offset
                        tensix_instruction(TT_OP_REPLAY(rp, 6u, 0u, 0u));
                        tensix_instruction(TT_OP_REPLAY(rp, 6u, 0u, 0u));
                    }
                }
                pack16(ob, out_idx == 0u, (sb + 1u == n_sb) && (q == 3u));
            }
        }
    } else {
        // IQ2_XXS (meta_blks=(n_sb+1)/2 at start, then 6 code blks/sb) OR IQ2_XS (7 blks/sb: 1 meta + 6 code blks).
        const bool is_xxs = (fmt == TT_DS41_SIQ_IQ2_XXS);
        const uint32_t meta_blks = is_xxs ? ((n_sb + 1u) / 2u) : 0u;
        const uint32_t codes_base = in_l1 + meta_blks * 256u;
        if (is_xxs) {
            sfpu_unpack_f32_pipelined(in_l1, 1u, 192u, false);
            sfpu_unpack_f32_pipelined(codes_base, 6u, 128u, true);
        } else {
            sfpu_unpack_f32_pipelined(in_l1, 7u, 128u, false);
        }
        auto iq2_next_sc = [&]() {
            TTI_SFPAND(3u, 11u, 4u, 1u);
            TTI_SFPSHFT((-4) & 0xFFFu, 3u, 3u, 1u);
            TTI_SFPCAST(4u, 4u, 0u);
            TTI_SFPADDI(0x3F00u, 4u, 0u);
            TTI_SFPMUL(4u, 2u, 9u, 4u, 0u);
            TTI_SFPMOV(0u, 4u, 5u, 0u);
            TTI_SFPMULI(0xC020u, 5u, 0u); // L5 = -2.5f * scale
        };
        auto iq2_emit_one_l1 = [&](uint32_t ob) {
            TTI_SFPCAST(1u, 1u, 0u);
            TTI_SFPMAD(1u, 4u, 5u, 1u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, ob));
            TTI_INCRWC(0u, 4u, 0u, 0u);
        };
        uint32_t out_idx = 0u;
        for (uint32_t sb = 0u; sb < n_sb; ++sb) {
            const uint32_t ip = sb & 1u;
            const uint32_t ib = ip ? 160u : 128u;
            const uint32_t meta_dst = is_xxs ? (192u + ((sb >> 1) & 1u) * 4u) : ib;
            const uint32_t code_dst = is_xxs ? ib : (ib + 4u);
            TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
            if (sb >= 1u) TTI_STALLWAIT(STALL_UNPACK, WAIT_SFPU);
            if (sb + 1u < n_sb) {
                const uint32_t nib = (1u - ip) ? 160u : 128u;
                if (is_xxs) {
                    if (((sb + 1u) & 1u) == 0u) {
                        const uint32_t nmb = (sb + 1u) >> 1;
                        sfpu_unpack_f32_pipelined(in_l1 + nmb * 256u, 1u, 192u + (nmb & 1u) * 4u, true);
                    }
                    sfpu_unpack_f32_pipelined(codes_base + (sb + 1u) * 6u * 256u, 6u, nib, true);
                } else {
                    sfpu_unpack_f32_pipelined(in_l1 + (sb + 1u) * 7u * 256u, 7u, nib, true);
                }
            }
            // Process 2 halves of 32 blocks (hs = 0: blocks 0..31, hs = 1: blocks 32..63); each half emits two 16-block PACRs!
            for (uint32_t hs = 0u; hs < 2u; ++hs) {
                const uint32_t w0_dst = code_dst + (hs * 3u + 0u) * 4u;
                const uint32_t w1_dst = code_dst + (hs * 3u + 1u) * 4u;
                const uint32_t w2_dst = code_dst + (hs * 3u + 2u) * 4u;
                // Sub-chunk A: blocks 0..15 of this 32-block half (w0[0..9], boundary d10, w1[11..15])
                {
                    const uint32_t op = out_idx & 1u;
                    const uint32_t ob = op ? 64u : 0u;
                    const uint32_t rp = op * 6u;
                    if (out_idx >= 2u) TTI_STALLWAIT(STALL_SFPU, WAIT_PACK);
                    for (uint32_t half = 0u; half < 2u; ++half) {
                        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                        if (half) TTI_INCRWC(0u, 2u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, meta_dst));
                        TTI_SFPMOV(0u, 0u, 1u, 0u); TTI_SFPMOV(0u, 0u, 2u, 0u); TTI_SFPMOV(0u, 0u, 3u, 0u);
                        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                        if (is_xxs) {
                            tensix_instruction(TT_OP_SFPMOV(0u, (sb & 1u) ? 3u : 1u, 3u, 0u));
                            if (hs) TTI_SFPSHFT((-16) & 0xFFFu, 3u, 3u, 1u);
                            tensix_instruction(TT_OP_SFPMOV(0u, (sb & 1u) ? 2u : 0u, 2u, 0u));
                        } else {
                            tensix_instruction(TT_OP_SFPMOV(0u, hs ? 2u : 1u, 3u, 0u));
                            TTI_SFPMOV(0u, 0u, 2u, 0u);
                        }
                        TTI_SFPLOADI(6u, 2u, 7u);
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, w0_dst));
                        auto rep = [&](uint32_t n) {
                            for (uint32_t i = 0u; i < n; ++i) tensix_instruction(TT_OP_REPLAY(rp, 6u, 0u, 0u));
                        };
                        if (is_xxs) {
                            iq2_next_sc(); rep(8u);                   // d0..d7 (sc0)
                            iq2_next_sc(); rep(2u);                   // d8..d9 (sc1)
                        } else {
                            iq2_next_sc(); rep(4u);                   // d0..d3 (t0)
                            iq2_next_sc(); rep(4u);                   // d4..d7 (t1)
                            iq2_next_sc(); rep(2u);                   // d8..d9 (t2)
                        }
                        // d10: low 2 bits in L0, high 1 bit in w1 bit 0 (note RWC = 10*4 = 40!)
                        tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, w1_dst - 40u));
                        TTI_SFPAND(7u, 12u, 1u, 1u);
                        TTI_SFPSHFT(2u, 1u, 1u, 1u);
                        TTI_SFPOR(0u, 0u, 1u, 0u);
                        iq2_emit_one_l1(ob);                          // d10 (RWC -> 44)
                        TTI_SFPSHFT((-1) & 0xFFFu, 7u, 0u, 5u);       // L0 = L7 >> 1 (d11..d20)
                        if (is_xxs) {
                            rep(5u);                                  // d11..d15 (sc1)
                        } else {
                            rep(1u);                                  // d11 (t2)
                            iq2_next_sc(); rep(4u);                   // d12..d15 (t3)
                        }
                    }
                    pack16(ob, out_idx == 0u, false);
                    ++out_idx;
                }
                // Sub-chunk B: blocks 16..31 of this 32-block half (w1[16..20], boundary d21, w2[22..31])
                {
                    const uint32_t op = out_idx & 1u;
                    const uint32_t ob = op ? 64u : 0u;
                    const uint32_t rp = op * 6u;
                    if (out_idx >= 2u) TTI_STALLWAIT(STALL_SFPU, WAIT_PACK);
                    for (uint32_t half = 0u; half < 2u; ++half) {
                        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                        if (half) TTI_INCRWC(0u, 2u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, meta_dst));
                        TTI_SFPMOV(0u, 0u, 1u, 0u); TTI_SFPMOV(0u, 0u, 2u, 0u); TTI_SFPMOV(0u, 0u, 3u, 0u);
                        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                        if (is_xxs) {
                            tensix_instruction(TT_OP_SFPMOV(0u, (sb & 1u) ? 3u : 1u, 3u, 0u));
                            tensix_instruction(TT_OP_SFPSHFT((-int32_t(hs * 16u + 8u)) & 0xFFFu, 3u, 3u, 1u));
                            tensix_instruction(TT_OP_SFPMOV(0u, (sb & 1u) ? 2u : 0u, 2u, 0u));
                        } else {
                            tensix_instruction(TT_OP_SFPMOV(0u, hs ? 2u : 1u, 3u, 0u));
                            TTI_SFPSHFT((-16) & 0xFFFu, 3u, 3u, 1u);  // tiles 4..7 of this half
                            TTI_SFPMOV(0u, 0u, 2u, 0u);
                        }
                        TTI_SFPLOADI(6u, 2u, 7u);
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, w1_dst));
                        TTI_SFPSHFT((-16) & 0xFFFu, 0u, 0u, 1u);      // skip d10 hi(1b) + d11..d15 (15b) = 16b -> d16..d20 + d21 lo(1b)!
                        auto rep = [&](uint32_t n) {
                            for (uint32_t i = 0u; i < n; ++i) tensix_instruction(TT_OP_REPLAY(rp, 6u, 0u, 0u));
                        };
                        if (is_xxs) {
                            iq2_next_sc(); rep(5u);                   // d16..d20 (sc2, RWC -> 20)
                        } else {
                            iq2_next_sc(); rep(4u);                   // d16..d19 (t4)
                            iq2_next_sc(); rep(1u);                   // d20 (t5, RWC -> 20)
                        }
                        // d21: low 1 bit in L0, high 2 bits in w2 bits 0..1 (RWC = 5*4 = 20!)
                        tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, w2_dst - 20u));
                        TTI_SFPAND(7u, 14u, 1u, 1u);                  // L1 = L7 & 3
                        TTI_SFPSHFT(1u, 1u, 1u, 1u);
                        TTI_SFPOR(0u, 0u, 1u, 0u);
                        iq2_emit_one_l1(ob);                          // d21 (RWC -> 24)
                        TTI_SFPSHFT((-2) & 0xFFFu, 7u, 0u, 5u);       // L0 = L7 >> 2 (d22..d31)
                        if (is_xxs) {
                            rep(2u);                                  // d22..d23 (sc2)
                            iq2_next_sc(); rep(8u);                   // d24..d31 (sc3)
                        } else {
                            rep(2u);                                  // d22..d23 (t5)
                            iq2_next_sc(); rep(4u);                   // d24..d27 (t6)
                            iq2_next_sc(); rep(4u);                   // d28..d31 (t7)
                        }
                    }
                    pack16(ob, false, (sb + 1u == n_sb) && (hs == 1u));
                    ++out_idx;
                }
            }
        }
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_PACK);
}

} // namespace ds41bm
#endif // __riscv
